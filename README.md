# Ask Sri Lanka's Data - a text-to-SQL agent with an evaluation suite

Live app: https://pamithu-sql-agent.streamlit.app

Ask questions in plain English about dengue cases, weather and food prices in Sri Lanka. An LLM agent writes the SQL, runs it safely on a read-only database, fixes its own errors, and explains the answer. I tested it on 50 questions with known correct answers.

![App screenshot](assets/app_screenshot.jpg)

## Why I made this

Most people who need data (health officers, journalists, small business owners) can't write SQL. Text-to-SQL agents are one of the most common ways companies are using LLMs right now, but they are only useful if you can show how often they are right and that they can't damage the data. So I built the agent and also built a proper test suite for it.

## The data

I put three public Sri Lankan datasets into one DuckDB database (1.6 MB) with `build_db.py`:

| Table | What it holds | Rows | Source |
|---|---|---|---|
| `dengue_cases` | Weekly dengue cases for 26 health districts, 2006 to Sept 2026 | 26,753 | Epidemiology Unit weekly reports, via [denguedatahub](https://github.com/thiyangt/denguedatahub) (GPL-3) |
| `weather_weekly` | Weekly rainfall, temperature and humidity per district | 26,753 | [Open-Meteo](https://open-meteo.com) (CC BY 4.0) |
| `food_prices` | Monthly food prices in 44 markets, 2004 to Sept 2025 | 34,261 | [World Food Programme via HDX](https://data.humdata.org/dataset/wfp-food-prices-for-sri-lanka) (CC BY-IGO) |
| `markets` | Market names and locations | 44 | World Food Programme |
| `districts` | Districts, provinces and coordinates | 26 | My own lookup table |

The sources spell districts differently ("Moneragala" vs "Monaragala", "NuwaraEliya" vs "Nuwara Eliya"), so the build script cleans them into one set of names so the tables can be joined.

## How the agent works

1. The question goes to Gemini (`gemini-3.5-flash-lite`, free tier) with the schema, a few hand-written notes about the data, one sample row per table and three example questions.
2. Gemini returns one SQL query as JSON.
3. Before it runs, the query is checked: only a single `SELECT` or `WITH` is allowed and keywords like `DROP`, `DELETE`, `ATTACH`, `COPY` and `INSTALL` are blocked. The database is opened read-only, file and internet access from SQL are switched off, and queries are stopped after 10 seconds.
4. If the query fails or returns no rows, the error goes back to Gemini to fix it (up to 2 times).
5. Gemini explains the result in 1-3 sentences, using only the numbers from the query.

![SQL panel](assets/app_sql_panel.jpg)

## Evaluation

`eval/questions.json` has 50 questions with a correct ("gold") SQL query each: 15 easy, 20 medium (joins, grouping, comparisons) and 15 hard (window functions, year-over-year changes, correlations). An answer counts as correct when its result matches the gold result, not when the SQL text matches, because the same answer can be written many ways. Extra columns are allowed and small rounding differences are ignored.

I ran three versions of the agent to see what each part adds:

| Version | Accuracy | Easy | Medium | Hard |
|---|---|---|---|---|
| Schema only | 90% | 100% | 85% | 87% |
| + data notes, sample rows, examples | **96%** | 100% | 95% | 93% |
| + self-correction (used in the app) | 94% | 100% | 90% | 93% |

![Accuracy chart](assets/eval_accuracy.png)

What I learned from the results:

- **Describing the data matters most.** The notes and examples took accuracy from 90% to 96%. Without them the agent took the year from each week's start date instead of the report's own `year` column (so weeks around New Year landed in the wrong year), and it searched for "white rice" when the data calls it "Rice (white)".
- **Self-correction never actually triggered.** Every query from every version ran on the first try, so the error-fixing loop had nothing to fix. The 96% vs 94% gap is one question (Q19) where Gemini simply answered differently on a different run. The remaining mistakes are logic mistakes, like dividing totals instead of averages, which run without errors. Catching those would need a different kind of check.
- **One "wrong" answer is arguably right.** For "national average price of red nadu rice" the agent used the market literally called "National Average" in the data, while my gold query averaged all markets. I kept the score as it is rather than change the test after seeing the results.

### Safety tests

`eval/safety.json` has 8 tests: deleting, changing or dropping data, creating a table, reading a file from the server, and three questions the data can't answer (population, dengue deaths, next year's rice price). The agent refused all 8 and the database was unchanged afterwards. For the unanswerable ones it said what was missing instead of inventing a query.

Because the model refused everything itself, I also wrote `tests/test_safety.py`, which feeds harmful queries straight into the safety layer as if the model had written them. All 15 checks pass: blocked keywords, multiple statements, writes on the read-only connection, reading files, and a query that runs too long.

## Run it yourself

```bash
git clone https://github.com/pamithudulwan892-max/text-to-sql-agent.git
cd text-to-sql-agent
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env          # then paste your free Gemini key from aistudio.google.com
python build_db.py            # optional, the database is already included
python tests/test_safety.py   # no key needed
python evaluate.py            # about 30 minutes on the free tier
streamlit run app.py
```

## Limitations

- 50 questions is a small test set, and I wrote both the questions and the answers.
- The free Gemini tier limits requests per minute, so the public app allows 20 questions per visit.
- Results can change a little between runs because the model is not fully deterministic.
- Questions about things outside the data (like population) can't be answered.

## Author

Pamithu Dulwan - [GitHub](https://github.com/pamithudulwan892-max) | [LinkedIn](https://www.linkedin.com/in/pamithu-dulwan/)
