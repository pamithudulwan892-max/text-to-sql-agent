# Streamlit chat app for the Sri Lanka text-to-SQL agent
# run with: streamlit run app.py
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
try:  # on Streamlit Cloud the key comes from the app's Secrets
    for k in ("GEMINI_API_KEY", "GEMINI_MODEL"):
        if k in st.secrets:
            os.environ[k] = st.secrets[k]
except Exception:
    pass

from agent import Agent, schema_text  # noqa: E402  (needs the key loaded first)

GITHUB_URL = "https://github.com/pamithudulwan892-max/text-to-sql-agent"
MAX_QUESTIONS = 20
EXAMPLES = [
    "Which 5 districts had the most dengue cases in 2026?",
    "How did the price of coconut change each year from 2021 to 2025?",
    "In which month do dengue cases usually peak?",
    "What percentage of 2026 dengue cases came from the Western province?",
    "Which market had the cheapest white rice in 2024?",
    "Is there a link between rainfall and dengue cases in Colombo?",
]

st.set_page_config(page_title="Ask Sri Lanka's Data", page_icon=":bar_chart:", layout="wide")


@st.cache_resource
def get_agent():
    return Agent("full")


@st.cache_data
def eval_results():
    p = Path("eval/results.json")
    return json.loads(p.read_text()) if p.exists() else None


def chart(df):
    """Draw a simple chart when the result has one label column and one number column."""
    if df is None or len(df) < 2 or len(df) > 60 or df.shape[1] != 2:
        return None
    x, y = df.columns
    if not pd.api.types.is_numeric_dtype(df[y]):
        return None
    is_time = pd.api.types.is_datetime64_any_dtype(df[x]) or df[x].astype(str).str.fullmatch(r"\d{4}").all() \
        or "date" in x.lower() or "week" in x.lower() or "month" in x.lower() or "year" in x.lower()
    fig = (px.line(df, x=x, y=y, markers=True) if is_time else px.bar(df, x=x, y=y))
    if pd.api.types.is_numeric_dtype(df[x]) and df[x].between(1900, 2100).all():
        fig.update_xaxes(type="category")  # years as labels, not 2,022.5
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    return fig


def show_result(r):
    if r.get("error") and r.get("df") is None:
        st.warning(f"I couldn't answer that: {r['error']}")
        return
    st.markdown(r["answer"] or "Here is what I found.")
    df = r["df"]
    fig = chart(df)
    if fig is not None:
        st.plotly_chart(fig, width="stretch", key=f"chart_{r['n']}")
    with st.expander("SQL used and full result"):
        st.code(r["sql"], language="sql")
        if r["fixes"]:
            st.caption(f"The first query failed, so the agent fixed it {r['fixes']} time(s) by itself.")
        st.dataframe(df, hide_index=True, width="stretch")
        st.caption(f"{len(df)} rows, answered in {r['seconds']} s")


st.title("Ask Sri Lanka's Data")
st.caption("Ask questions in plain English about dengue cases, weather and food prices in Sri Lanka. "
           "An AI agent writes the SQL, runs it safely on a read-only database and explains the answer.")

tab_ask, tab_eval, tab_data, tab_about = st.tabs(["Ask", "How well it works", "The data", "About"])

with tab_ask:
    if "history" not in st.session_state:
        st.session_state.history = []
    st.write("**Try one:**")
    cols = st.columns(3)
    clicked = None
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 3].button(ex, key=f"ex{i}", width="stretch"):
            clicked = ex

    for item in st.session_state.history:
        with st.chat_message("user"):
            st.write(item["question"])
        with st.chat_message("assistant"):
            show_result(item)

    typed = st.chat_input("Ask a question, e.g. Which district had the most dengue cases in 2019?")
    question = typed or clicked
    if question:
        if len(st.session_state.history) >= MAX_QUESTIONS:
            st.info(f"This free demo allows {MAX_QUESTIONS} questions per visit. Refresh the page to start again.")
        else:
            with st.chat_message("user"):
                st.write(question)
            with st.chat_message("assistant"):
                with st.spinner("Writing and running the SQL..."):
                    try:
                        res = get_agent().ask(question)
                        item = {"question": question, "sql": res.sql, "df": res.df, "answer": res.answer,
                                "error": res.error, "seconds": res.seconds,
                                "fixes": max(0, len(res.attempts) - 1), "n": len(st.session_state.history)}
                    except Exception as e:
                        item = {"question": question, "sql": "", "df": None, "answer": "", "error": str(e),
                                "seconds": 0, "fixes": 0, "n": len(st.session_state.history)}
                show_result(item)
            st.session_state.history.append(item)

with tab_eval:
    ev = eval_results()
    if not ev:
        st.info("Run `python evaluate.py` to create the evaluation results.")
    else:
        m = ev["modes"]
        st.write(f"I tested the agent on **{ev['n_questions']} questions** with known correct answers "
                 "(15 easy, 20 medium, 15 hard). An answer counts as correct only if its result matches the "
                 "correct result exactly.")
        a, b, c = st.columns(3)
        a.metric("Schema only", f"{m['basic']['accuracy']:.0%}")
        b.metric("+ data notes and examples", f"{m['docs']['accuracy']:.0%}",
                 f"{(m['docs']['accuracy'] - m['basic']['accuracy']) * 100:+.0f} points")
        c.metric("+ self-correction (this app)", f"{m['full']['accuracy']:.0%}",
                 f"{(m['full']['accuracy'] - m['docs']['accuracy']) * 100:+.0f} points")
        if Path("assets/eval_accuracy.png").exists():
            st.image("assets/eval_accuracy.png")
        table = pd.DataFrame({k: {"Accuracy": f"{v['accuracy']:.0%}",
                                  "Easy": f"{v['by_level'].get('easy', 0):.0%}",
                                  "Medium": f"{v['by_level'].get('medium', 0):.0%}",
                                  "Hard": f"{v['by_level'].get('hard', 0):.0%}",
                                  "Queries that ran": f"{v['ran_without_error']:.0%}",
                                  "Avg seconds": v["avg_seconds"]} for k, v in m.items()}).T
        table.index = ["Schema only", "+ notes and examples", "+ self-correction"]
        st.dataframe(table, width="stretch")
        s = ev["safety"]
        st.write(f"**Safety and honesty tests:** passed {s['passed']} of {s['total']}. These include requests "
                 "to delete or change data, read files from the server, and questions the data can't answer "
                 f"(it should say so instead of inventing). Database unchanged after the tests: "
                 f"**{'yes' if s['database_unchanged'] else 'no'}**.")
        st.dataframe(pd.DataFrame(s["details"])[["kind", "question", "passed"]], hide_index=True, width="stretch")

with tab_data:
    st.markdown("""
| Table | What it holds | Source |
|---|---|---|
| `dengue_cases` | Weekly dengue cases for 26 health districts, late 2006 to Sept 2026 | Epidemiology Unit weekly reports, via [denguedatahub](https://github.com/thiyangt/denguedatahub) (GPL-3) |
| `weather_weekly` | Weekly rainfall, temperature and humidity per district | [Open-Meteo](https://open-meteo.com) (CC BY 4.0) |
| `food_prices` | Monthly food prices in 44 markets, 2004 to Sept 2025 | [World Food Programme via HDX](https://data.humdata.org/dataset/wfp-food-prices-for-sri-lanka) (CC BY-IGO) |
| `markets` | Market names and locations | World Food Programme |
| `districts` | Districts, provinces and coordinates | My own lookup table |
""")
    st.code(schema_text(get_agent().con, with_samples=False), language="text")

with tab_about:
    st.markdown(f"""
**How it works**
1. Your question goes to Google Gemini together with a description of the database and a few examples.
2. Gemini writes one SQL query. Before it runs, it is checked: only `SELECT` is allowed, the database is
   opened read-only, file and internet access are switched off, and slow queries are stopped after 10 seconds.
3. If the query fails or returns nothing, the error is sent back so the agent can fix it (up to 2 times).
4. Gemini then explains the result in plain words, using only the numbers from the query.

**Code:** [{GITHUB_URL}]({GITHUB_URL})
""")
    st.caption("Learning project. Always check the SQL for important decisions.")
