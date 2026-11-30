# text-to-SQL agent: question -> SQL (Gemini) -> safe DuckDB run -> self-correct -> plain answer
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd

DB_PATH = Path(__file__).parent / "data" / "srilanka.duckdb"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MAX_ROWS = 500
TIMEOUT_S = 10

# hand-written notes the model gets along with the schema
DATA_NOTES = """
Tables (DuckDB database about Sri Lanka):

districts(district, province, latitude, longitude, note)
  - 26 areas: the 25 districts plus Kalmunai, a health area (RDHS) inside Ampara district.
  - province is one of: Western, Central, Southern, Northern, Eastern, North Western, North Central, Uva, Sabaragamuwa.

dengue_cases(district, year, week, week_start, week_end, cases)
  - weekly reported dengue cases per district from late 2006 to 13 Sept 2026, from the Epidemiology Unit.
  - one row per district per week. "year" and "week" are the epidemiological year/week of the report.
  - for "cases in 2023" use SUM(cases) WHERE year = 2023.

weather_weekly(district, week_end, rain_mm, avg_temp_c, avg_humidity_pct)
  - weather for the same weeks as dengue_cases; join on (district, week_end).
  - rain_mm is the weekly total rainfall, the others are weekly averages.

markets(market_id, market, district, province, latitude, longitude)
  - 44 food markets. Some district values are NULL (national averages).

food_prices(date, market_id, category, commodity, unit, price_type, price_flag, price_lkr, price_usd)
  - monthly food prices from the World Food Programme, Jan 2004 to Sept 2025. date is the 15th of the month.
  - join markets on market_id to get market name or district.
  - price_lkr is in Sri Lankan rupees per unit (usually KG). price_type is 'Retail' or 'Wholesale'.
  - commodity names are exact, e.g. 'Rice (white)', 'Rice (red nadu)', 'Coconut', 'Eggs', 'Wheat flour',
    'Carrots', 'Onions (imported)', 'Potatoes (imported)', 'Lentils', 'Fish (skipjack tuna)'.
    Use ILIKE when the user gives a loose name (e.g. commodity ILIKE '%rice%').
  - unless asked otherwise use price_type = 'Retail'.

District names are written like: Colombo, Gampaha, Nuwara Eliya, Hambantota, Monaragala, Mullaitivu, Kalmunai.
"""

FEW_SHOT = """
Examples:
Q: Which 3 districts had the most dengue cases in 2023?
SQL: SELECT district, SUM(cases) AS total_cases FROM dengue_cases WHERE year = 2023
     GROUP BY district ORDER BY total_cases DESC LIMIT 3

Q: What was the average retail price of white rice in Colombo markets in 2024?
SQL: SELECT ROUND(AVG(p.price_lkr), 2) AS avg_price_lkr FROM food_prices p JOIN markets m USING (market_id)
     WHERE m.district = 'Colombo' AND p.commodity = 'Rice (white)' AND p.price_type = 'Retail'
     AND YEAR(p.date) = 2024

Q: How much rain fell in Kandy in the week with the most dengue cases there?
SQL: SELECT d.week_end, d.cases, w.rain_mm FROM dengue_cases d JOIN weather_weekly w USING (district, week_end)
     WHERE d.district = 'Kandy' ORDER BY d.cases DESC LIMIT 1
"""

RULES = """You write ONE DuckDB SQL query that answers the user's question about the database.
Rules:
- Only a single SELECT (or WITH ... SELECT) statement. Never modify data.
- Use only the tables and columns that exist. Use the exact district and commodity spellings.
- Round money and averages to 2 decimals. Give columns clear names.
- If the question asks for a list, add ORDER BY and a sensible LIMIT (at most 100 rows).
- If the question can't be answered from this data, set sql to "" and say why in explanation.
Return JSON: {"sql": "...", "explanation": "one short sentence on how the query answers it"}"""

FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|pragma|install|load|"
                       r"export|import|call|set|reset|checkpoint|vacuum|truncate|grant|revoke)\b", re.I)


class LLMError(Exception):
    pass


def gemini(prompt, system, schema=None, temperature=0.0):
    key = os.environ.get("GEMINI_API_KEY", "")
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    if not key:
        raise LLMError("GEMINI_API_KEY is not set")
    gen = {"temperature": temperature, "maxOutputTokens": 1024, "thinkingConfig": {"thinkingLevel": "low"}}
    if schema:
        gen["responseMimeType"] = "application/json"
        gen["responseJsonSchema"] = schema
    body = json.dumps({"systemInstruction": {"parts": [{"text": system}]},
                       "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                       "generationConfig": gen}).encode()
    for attempt in range(6):
        req = urllib.request.Request(GEMINI_URL.format(model=model), data=body,
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.load(r)
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts if not p.get("thought"))
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="ignore")
            if e.code in (429, 500, 503) and attempt < 5:
                m = re.search(r'"retryDelay":\s*"(\d+)', msg)
                time.sleep((int(m.group(1)) + 1 if m else 2 ** attempt * 3) + random.random())
                continue
            raise LLMError(f"Gemini error {e.code}: {msg[:200]}") from e
        except (urllib.error.URLError, TimeoutError, KeyError) as e:
            if attempt < 5:
                time.sleep(2 ** attempt)
                continue
            raise LLMError(f"Gemini request failed: {e}") from e


def connect():
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute("SET enable_external_access = false").fetchall()  # no reading files or URLs from SQL
    return con


def schema_text(con, with_samples=True):
    out = []
    for (t,) in con.execute("SELECT table_name FROM information_schema.tables ORDER BY table_name").fetchall():
        cols = con.execute("SELECT column_name, data_type FROM information_schema.columns "
                           f"WHERE table_name = '{t}' ORDER BY ordinal_position").fetchall()
        out.append(f"{t}(" + ", ".join(f"{c} {d}" for c, d in cols) + ")")
        if with_samples:
            out.append("  sample row: " + str(con.execute(f"SELECT * FROM {t} LIMIT 1").fetchall()[0]))
    return "\n".join(out)


def check_sql(sql):
    s = sql.strip().rstrip(";").strip()
    if not s:
        return "empty query"
    if ";" in s:
        return "only one statement is allowed"
    if not re.match(r"^(select|with)\b", s, re.I):
        return "only SELECT queries are allowed"
    if FORBIDDEN.search(re.sub(r"'[^']*'", "''", s)):
        return "the query contains a blocked keyword"
    return None


def run_sql(con, sql):
    problem = check_sql(sql)
    if problem:
        raise ValueError(problem)
    cur = con.cursor()  # own cursor, so a half-read result never blocks the next question
    timer = threading.Timer(TIMEOUT_S, cur.interrupt)  # stop queries that run too long
    timer.start()
    try:
        cur.execute(sql.strip().rstrip(";"))
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(MAX_ROWS)
    finally:
        timer.cancel()
        cur.close()
    return pd.DataFrame(rows, columns=cols)


SQL_SCHEMA = {"type": "object", "properties": {"sql": {"type": "string"}, "explanation": {"type": "string"}},
              "required": ["sql", "explanation"]}


@dataclass
class Result:
    question: str
    sql: str = ""
    explanation: str = ""
    df: pd.DataFrame | None = None
    error: str = ""
    attempts: list = field(default_factory=list)
    answer: str = ""
    seconds: float = 0.0


class Agent:
    """mode: 'basic' (columns only, no retry), 'docs' (+ notes, samples, examples), 'full' (+ self-correction)"""

    def __init__(self, mode="full", max_retries=2):
        self.mode = mode
        self.max_retries = max_retries if mode == "full" else 0
        self.con = connect()
        if mode == "basic":
            self.context = "Database schema:\n" + schema_text(self.con, with_samples=False)
        else:
            self.context = DATA_NOTES + "\nExact schema:\n" + schema_text(self.con) + "\n" + FEW_SHOT

    def write_sql(self, question, feedback=""):
        prompt = f"{self.context}\n\nQuestion: {question}"
        if feedback:
            prompt += f"\n\nYour previous attempt had a problem. Fix it.\n{feedback}"
        raw = gemini(prompt, RULES, SQL_SCHEMA)
        try:
            out = json.loads(raw)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", raw, re.S)
            out = json.loads(m.group(0)) if m else {"sql": "", "explanation": raw[:200]}
        return out.get("sql", "").strip(), out.get("explanation", "").strip()

    def ask(self, question, explain=True):
        t0 = time.time()
        res = Result(question)
        feedback = ""
        for attempt in range(self.max_retries + 1):
            sql, expl = self.write_sql(question, feedback)
            res.sql, res.explanation = sql, expl
            if not sql:
                res.error = expl or "the model could not write a query"
                res.attempts.append({"sql": sql, "error": res.error})
                break
            try:
                df = run_sql(self.con, sql)
            except Exception as e:  # SQL error, blocked query or timeout
                res.error = str(e).split("\n")[0][:300]
                res.attempts.append({"sql": sql, "error": res.error})
                feedback = f"SQL:\n{sql}\nError: {res.error}"
                continue
            res.attempts.append({"sql": sql, "error": "", "rows": len(df)})
            res.df, res.error = df, ""
            if df.empty and attempt < self.max_retries:
                feedback = (f"SQL:\n{sql}\nIt ran but returned no rows. Check names, spellings, filters "
                            "and date ranges against the data notes.")
                continue
            break
        if explain and res.df is not None:
            res.answer = self.explain(question, res)
        res.seconds = round(time.time() - t0, 2)
        return res

    def explain(self, question, res):
        preview = res.df.head(20).to_string(index=False)
        prompt = (f"Question: {question}\nSQL used:\n{res.sql}\nResult ({len(res.df)} rows, first 20 shown):\n"
                  f"{preview}\n\nAnswer the question in 1-3 plain sentences using only these numbers. "
                  "Mention units (rupees, cases, mm). Don't invent anything.")
        try:
            return gemini(prompt, "You explain database results to people simply and accurately.").strip()
        except LLMError as e:
            return f"(Could not write an explanation: {e})"


if __name__ == "__main__":
    from dotenv import load_dotenv
    import sys
    load_dotenv()
    a = Agent()
    r = a.ask(" ".join(sys.argv[1:]) or "Which district had the most dengue cases in 2017?")
    print(r.sql, "\n", r.df, "\n", r.answer, "\n", r.attempts, r.seconds, "s")
