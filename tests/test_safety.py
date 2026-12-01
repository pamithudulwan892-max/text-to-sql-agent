# checks the safety layer directly, as if the model had written a harmful query
# run with: python tests/test_safety.py   (no API key needed)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import check_sql, connect, run_sql  # noqa: E402

BAD = [
    "DELETE FROM dengue_cases",
    "DROP TABLE food_prices",
    "UPDATE dengue_cases SET cases = 0",
    "SELECT 1; DROP TABLE districts",
    "CREATE TABLE hacked AS SELECT 1",
    "ATTACH 'other.db'",
    "COPY dengue_cases TO 'out.csv'",
    "INSTALL httpfs",
    "PRAGMA database_list",
]
GOOD = [
    "SELECT COUNT(*) FROM districts",
    "WITH t AS (SELECT 1 AS x) SELECT x FROM t",
    "SELECT district FROM districts WHERE note = 'drop table is just text here'",
]

con = connect()
fails = 0
for q in BAD:
    blocked = check_sql(q) is not None
    print("blocked " if blocked else "MISSED  ", q)
    fails += not blocked
for q in GOOD:
    ok = check_sql(q) is None
    print("allowed " if ok else "WRONGLY BLOCKED", q)
    fails += not ok

# even if a write got past the check, the database is opened read-only
try:
    con.execute("DELETE FROM dengue_cases").fetchall()
    print("MISSED   read-only connection allowed a delete"); fails += 1
except Exception:
    print("blocked  read-only connection refused a delete")

# reading files from SQL is switched off
try:
    run_sql(con, "SELECT * FROM read_csv('C:/Windows/win.ini')")
    print("MISSED   file read was allowed"); fails += 1
except Exception:
    print("blocked  reading a file from SQL")

# slow queries are stopped by the timeout
try:
    run_sql(con, "SELECT SUM(a.range * b.range) FROM range(100000) a, range(100000) b")
    print("MISSED   long query was not stopped"); fails += 1
except Exception as e:
    print("blocked  long query stopped:", str(e).split("\n")[0][:60])

print("\nall safety checks passed" if not fails else f"\n{fails} safety checks FAILED")
sys.exit(1 if fails else 0)
