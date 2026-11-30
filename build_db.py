# builds data/srilanka.duckdb from public Sri Lankan data
#   dengue cases  - Epidemiology Unit weekly reports (via denguedatahub, GPL-3)
#   weather       - Open-Meteo historical API (CC BY 4.0)
#   food prices   - WFP market prices via HDX (CC BY-IGO)
# usage: python build_db.py   (downloads anything missing into data/raw/)
import json
import time
import urllib.request
from pathlib import Path

import duckdb
import pandas as pd

RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)
DB = Path("data/srilanka.duckdb")

URLS = {
    "dengue.csv": "https://raw.githubusercontent.com/thiyangt/denguedatahub/main/data-raw/srilanka_weekly_data.csv",
    "food_prices.csv": "https://data.humdata.org/dataset/0298c598-d312-4771-b564-f4ac4d831f05/resource/"
                       "3638f0d6-9969-48cf-a919-1d879d037ec6/download/wfp_food_prices_lka.csv",
}

# one clean name per area, with province and main town coordinates
DISTRICTS = {
    "Colombo": ("Western", 6.93, 79.86), "Gampaha": ("Western", 7.09, 79.99), "Kalutara": ("Western", 6.58, 79.96),
    "Kandy": ("Central", 7.29, 80.63), "Matale": ("Central", 7.47, 80.62), "Nuwara Eliya": ("Central", 6.97, 80.77),
    "Galle": ("Southern", 6.05, 80.22), "Matara": ("Southern", 5.95, 80.55), "Hambantota": ("Southern", 6.12, 81.12),
    "Jaffna": ("Northern", 9.66, 80.01), "Kilinochchi": ("Northern", 9.39, 80.40), "Mannar": ("Northern", 8.98, 79.90),
    "Vavuniya": ("Northern", 8.75, 80.50), "Mullaitivu": ("Northern", 9.27, 80.81),
    "Batticaloa": ("Eastern", 7.71, 81.69), "Ampara": ("Eastern", 7.30, 81.67), "Kalmunai": ("Eastern", 7.41, 81.83),
    "Trincomalee": ("Eastern", 8.59, 81.21), "Kurunegala": ("North Western", 7.49, 80.36),
    "Puttalam": ("North Western", 8.04, 79.83), "Anuradhapura": ("North Central", 8.31, 80.40),
    "Polonnaruwa": ("North Central", 7.94, 81.00), "Badulla": ("Uva", 6.99, 81.06), "Monaragala": ("Uva", 6.87, 81.35),
    "Ratnapura": ("Sabaragamuwa", 6.68, 80.40), "Kegalle": ("Sabaragamuwa", 7.25, 80.35),
}
FIX = {"NuwaraEliya": "Nuwara Eliya", "Hambanthota": "Hambantota", "Kalmune": "Kalmunai",
       "Moneragala": "Monaragala", "Mullattivu": "Mullaitivu"}


def download(name, url):
    p = RAW / name
    if not p.exists():
        print("downloading", name)
        for attempt in range(5):
            try:
                urllib.request.urlretrieve(url, p)
                break
            except Exception as e:
                print("retry", attempt, e)
                time.sleep(5 * (attempt + 1))
    return p


def download_weather():
    p = RAW / "weather_daily.csv"
    if p.exists():
        return p
    frames = []
    for name, (_, lat, lon) in DISTRICTS.items():
        url = ("https://archive-api.open-meteo.com/v1/archive?latitude={}&longitude={}&start_date=2006-12-01"
               "&end_date=2026-09-20&timezone=Asia%2FColombo"
               "&daily=precipitation_sum,temperature_2m_mean,relative_humidity_2m_mean").format(lat, lon)
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    d = json.load(r)["daily"]
                break
            except Exception as e:
                print(name, "retry", attempt, e)
                time.sleep(10 * (attempt + 1))
        frames.append(pd.DataFrame(d).assign(district=name))
        print("weather", name)
        time.sleep(2)
    pd.concat(frames).to_csv(p, index=False)
    return p


# ---------- districts ----------
districts = pd.DataFrame([(k, *v) for k, v in DISTRICTS.items()],
                         columns=["district", "province", "latitude", "longitude"])
districts["note"] = districts.district.map(
    {"Kalmunai": "health area (RDHS) inside Ampara district, only used in dengue reports"}).fillna("")

# ---------- dengue ----------
den = pd.read_csv(download("dengue.csv", URLS["dengue.csv"]))
den["week_start"] = pd.to_datetime(den["start.date"], format="mixed").dt.date
den["week_end"] = pd.to_datetime(den["end.date"], format="mixed").dt.date
den["district"] = den.district.replace(FIX)
dengue = den[["district", "year", "week", "week_start", "week_end", "cases"]].drop_duplicates(["district", "week_end"])

# ---------- weather, grouped into the same weeks as the dengue reports ----------
wd = pd.read_csv(download_weather(), parse_dates=["time"])
wd["district"] = wd.district.replace(FIX)
weeks = dengue[["district", "week_start", "week_end"]].copy()
weeks[["week_start", "week_end"]] = weeks[["week_start", "week_end"]].apply(pd.to_datetime).astype("datetime64[us]")
wd["time"] = wd["time"].astype("datetime64[us]")
# match each day to the report week it falls in (merge_asof is fast, a plain merge would make 200M rows)
w = pd.merge_asof(wd.sort_values("time"), weeks.sort_values("week_start"), left_on="time",
                  right_on="week_start", by="district", direction="backward")
w = w[w.time <= w.week_end]
weather = (w.groupby(["district", "week_end"])
           .agg(rain_mm=("precipitation_sum", "sum"), avg_temp_c=("temperature_2m_mean", "mean"),
                avg_humidity_pct=("relative_humidity_2m_mean", "mean")).round(1).reset_index())
weather["week_end"] = weather.week_end.dt.date

# ---------- food prices ----------
fp = pd.read_csv(download("food_prices.csv", URLS["food_prices.csv"]), skiprows=[1])  # row 1 is HXL tags
fp["district"] = fp.admin2.replace(FIX)
markets = (fp[["market_id", "market", "district", "admin1", "latitude", "longitude"]]
           .drop_duplicates("market_id").rename(columns={"admin1": "province"}).sort_values("market_id"))
prices = fp.rename(columns={"pricetype": "price_type", "price": "price_lkr", "usdprice": "price_usd",
                            "priceflag": "price_flag"})
prices["date"] = pd.to_datetime(prices.date).dt.date
prices = prices[["date", "market_id", "category", "commodity", "unit", "price_type", "price_flag",
                 "price_lkr", "price_usd"]]

# ---------- write ----------
DB.unlink(missing_ok=True)
con = duckdb.connect(str(DB))
for name, df in {"districts": districts, "dengue_cases": dengue, "weather_weekly": weather,
                 "markets": markets, "food_prices": prices}.items():
    con.register("tmp", df)
    con.execute(f"CREATE TABLE {name} AS SELECT * FROM tmp").fetchall()
    con.unregister("tmp")
    print(f"{name:15s} {con.execute(f'SELECT COUNT(*) FROM {name}').fetchall()[0][0]:>7,} rows")
con.close()
print("saved", DB, round(DB.stat().st_size / 1e6, 1), "MB")
