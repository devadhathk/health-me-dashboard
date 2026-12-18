import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

# Paths
RAW_CSV = Path("data/raw/owid-covid-data.csv")
DB_PATH = Path("data/processed/health_me.db")

# 10 countries across regions (includes India & key global health regions)
TARGET_COUNTRIES = [
    "India",
    "Kenya",
    "Nigeria",
    "Ethiopia",
    "Vietnam",
    "Indonesia",
    "Brazil",
    "Peru",
    "United States",
    "United Kingdom",
]

COLUMNS_TO_USE = [
    "iso_code",
    "continent",
    "location",
    "date",
    "total_cases",
    "new_cases",
    "total_deaths",
    "new_deaths",
    "population",
]


def run_etl_and_audit() -> None:
    print("1. Loading raw CSV...")
    df = pd.read_csv(RAW_CSV, usecols=COLUMNS_TO_USE)

    # Audit check: count aggregate rows (like 'World', 'Asia') that start with 'OWID_'
    aggregate_rows = df["iso_code"].astype(str).str.startswith("OWID_").sum()
    print(f"   Raw rows: {len(df):,} | Aggregate rows excluded: {aggregate_rows:,}")

    # Filter to our 10 target countries
    df = df[df["location"].isin(TARGET_COUNTRIES)].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["location", "date"]).reset_index(drop=True)

    # 2. M&E Data Quality Audit (BEFORE cleaning)
    print("2. Running M&E data quality audit...")
    audit_rows = []
    for country, group in df.groupby("location"):
        total_days = len(group)
        missing_cases = int(group["new_cases"].isna().sum())
        negative_cases = int((group["new_cases"] < 0).sum())
        completeness_pct = round(((total_days - missing_cases) / total_days) * 100, 2)

        audit_rows.append(
            {
                "location": country,
                "start_date": group["date"].min().strftime("%Y-%m-%d"),
                "end_date": group["date"].max().strftime("%Y-%m-%d"),
                "total_days": total_days,
                "missing_new_cases": missing_cases,
                "negative_anomalies": negative_cases,
                "completeness_pct": completeness_pct,
            }
        )

    audit_df = pd.DataFrame(audit_rows).sort_values("completeness_pct")

    # 3. Clean data with NumPy & pandas
    print("3. Cleaning anomalies and computing 7-day rolling metrics...")
    # Replace negative reporting corrections with NaN, then fill missing daily counts with 0
    df["new_cases_clean"] = np.where(df["new_cases"] < 0, np.nan, df["new_cases"])
    df["new_cases_clean"] = df["new_cases_clean"].fillna(0.0)

    df["new_deaths_clean"] = np.where(df["new_deaths"] < 0, np.nan, df["new_deaths"])
    df["new_deaths_clean"] = df["new_deaths_clean"].fillna(0.0)

    # 7-day rolling average smooths out weekend reporting dips
    df["cases_7d_avg"] = (
        df.groupby("location")["new_cases_clean"]
        .transform(lambda s: s.rolling(window=7, min_periods=1).mean())
        .round(2)
    )

    # Normalize per 100,000 people so countries of different sizes can be compared fairly
    df["cases_per_100k"] = np.where(
        df["population"] > 0,
        ((df["cases_7d_avg"] / df["population"]) * 100_000).round(3),
        0.0,
    )

    # Store date as ISO string (YYYY-MM-DD) for clean SQLite querying
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")

    clean_cols = [
        "iso_code",
        "continent",
        "location",
        "date",
        "population",
        "new_cases_clean",
        "new_deaths_clean",
        "cases_7d_avg",
        "cases_per_100k",
    ]
    clean_df = df[clean_cols].rename(
        columns={"new_cases_clean": "new_cases", "new_deaths_clean": "new_deaths"}
    )

    # 4. Load into SQLite
    print(f"4. Saving tables to SQLite at {DB_PATH}...")
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        clean_df.to_sql("daily_surveillance", conn, if_exists="replace", index=False)
        audit_df.to_sql("data_quality_audit", conn, if_exists="replace", index=False)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_loc_date ON daily_surveillance (location, date)"
        )

    print("\n--- M&E Data Quality Audit Summary ---")
    print(audit_df.to_string(index=False))
    print(f"\nDone! Loaded {len(clean_df):,} cleaned rows into {DB_PATH}.")


if __name__ == "__main__":
    run_etl_and_audit()