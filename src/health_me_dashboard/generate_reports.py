import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

DB_PATH = Path("data/processed/health_me.db")
REPORTS_DIR = Path("reports")
XLSX_PATH = REPORTS_DIR / "me_validation_report.xlsx"
MD_PATH = REPORTS_DIR / "audit_report.md"


def df_to_markdown(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a GitHub-flavored Markdown table without extra dependencies."""
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in df.itertuples(index=False):
        vals = [f"{v:,.2f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def style_worksheet(ws) -> None:
    """Apply clean header styling, freeze panes, and auto-fit column widths."""
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)

    ws.freeze_panes = "A2"
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for col in ws.columns:
        max_len = max(len(str(cell.value)) if cell.value is not None else 0 for cell in col)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 38)


def generate_reports() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        audit_df = pd.read_sql_query("SELECT * FROM data_quality_audit", conn)
        eval_df = pd.read_sql_query("SELECT * FROM model_evaluation", conn)
        country_summary_df = pd.read_sql_query(
            """
            SELECT
                location,
                continent,
                CAST(MAX(population) AS INTEGER) AS population,
                COUNT(*) AS days_tracked,
                ROUND(SUM(new_cases), 0) AS total_cleaned_cases,
                ROUND(SUM(new_deaths), 0) AS total_cleaned_deaths,
                ROUND(MAX(cases_7d_avg), 1) AS peak_7d_avg_cases,
                ROUND(MAX(cases_per_100k), 3) AS peak_cases_per_100k
            FROM daily_surveillance
            GROUP BY location, continent
            ORDER BY total_cleaned_cases DESC
            """,
            conn,
        )
        monthly_clean_df = pd.read_sql_query(
            """
            SELECT
                location,
                SUBSTR(date, 1, 7) AS year_month,
                COUNT(*) AS days_recorded,
                ROUND(SUM(new_cases), 1) AS total_new_cases,
                ROUND(SUM(new_deaths), 1) AS total_new_deaths,
                ROUND(AVG(cases_7d_avg), 2) AS avg_7d_cases,
                ROUND(MAX(cases_per_100k), 3) AS peak_cases_per_100k
            FROM daily_surveillance
            GROUP BY location, SUBSTR(date, 1, 7)
            ORDER BY location, year_month
            """,
            conn,
        )

    # Add validation flags to audit & evaluation tables
    audit_df["validation_status"] = audit_df["completeness_pct"].apply(
        lambda x: "PASS (>=95%)" if x >= 95.0 else "REVIEW (<95%)"
    )

    eval_df["rmse_vs_baseline"] = (eval_df["ml_rmse"] - eval_df["baseline_rmse"]).round(2)
    eval_df["lower_rmse_model"] = eval_df.apply(
        lambda r: "Random Forest" if r["ml_rmse"] < r["baseline_rmse"] else "Naive Baseline",
        axis=1,
    )

    # Build Executive Summary table for Excel
    total_days = int(audit_df["total_days"].sum())
    total_missing = int(audit_df["missing_new_cases"].sum())
    total_negatives = int(audit_df["negative_anomalies"].sum())
    avg_completeness = round(float(audit_df["completeness_pct"].mean()), 2)
    rf_wins = int((eval_df["lower_rmse_model"] == "Random Forest").sum())
    base_wins = int((eval_df["lower_rmse_model"] == "Naive Baseline").sum())

    exec_summary_df = pd.DataFrame(
        [
            {"Metric": "Report Generated Date", "Value": str(date.today()), "Notes": "Automated from SQLite"},
            {"Metric": "Monitored Countries", "Value": len(audit_df), "Notes": "Global health multi-region cohort"},
            {"Metric": "Total Daily Surveillance Records", "Value": total_days, "Notes": "Post-filter daily country records"},
            {"Metric": "Average Reporting Completeness (%)", "Value": avg_completeness, "Notes": "Pre-cleaning raw completeness"},
            {"Metric": "Total Missing Case Days Handled", "Value": total_missing, "Notes": "Imputed to 0 after anomaly check"},
            {"Metric": "Negative Reporting Anomalies Fixed", "Value": total_negatives, "Notes": "Flagged via NumPy and replaced"},
            {"Metric": "Total Forecast Test Days Evaluated", "Value": int(eval_df["test_days"].sum()), "Notes": "Chronological 20% holdout split"},
            {"Metric": "Lower RMSE: Random Forest vs Baseline", "Value": f"{rf_wins} vs {base_wins}", "Notes": "Across 10 monitored countries"},
        ]
    )

    # 1. Export formatted Excel Validation Report (.xlsx)
    with pd.ExcelWriter(XLSX_PATH, engine="openpyxl") as writer:
        exec_summary_df.to_excel(writer, sheet_name="Executive_Summary", index=False)
        audit_df.to_excel(writer, sheet_name="Data_Quality_Audit", index=False)
        eval_df.to_excel(writer, sheet_name="Model_Evaluation", index=False)
        country_summary_df.to_excel(writer, sheet_name="Country_Summary", index=False)
        monthly_clean_df.to_excel(writer, sheet_name="Monthly_Clean_Data", index=False)

        for ws in writer.sheets.values():
            style_worksheet(ws)

    # 2. Generate 1-page Markdown Audit Report (audit_report.md)
    lowest_row = audit_df.sort_values("completeness_pct").iloc[0]
    highest_neg = audit_df.sort_values("negative_anomalies", ascending=False).iloc[0]

    report_md = f"""# Public Health Surveillance M&E Data Quality & Validation Report

**Date:** {date.today()} | **Dataset:** Our World in Data (WHO COVID-19 Archive) | **Scope:** {len(audit_df)} Countries ({total_days:,} daily records)

---

## 1. Executive Summary

Before modeling or dashboard reporting, raw daily surveillance records were audited for structural and reporting anomalies. Across the {len(audit_df)} monitored countries, average raw reporting completeness was **{avg_completeness:.2f}%**, with **{total_missing:,} missing daily case records** and **{total_negatives:,} negative reporting corrections** identified and cleaned prior to SQLite storage.

* **Lowest pre-cleaning completeness:** `{lowest_row['location']}` ({lowest_row['completeness_pct']:.2f}%, {int(lowest_row['missing_new_cases']):,} missing days).
* **Highest negative anomaly count:** `{highest_neg['location']}` ({int(highest_neg['negative_anomalies']):,} negative daily case entries).
* **Aggregate exclusion:** All non-country aggregate rows (`OWID_*`, e.g., *World*, *Asia*) were excluded to prevent double-counting.

---

## 2. Cleaning & Validation Rules Applied

1. **Anomaly Flagging:** Negative daily `new_cases` and `new_deaths` (retrospective data corrections) were flagged via NumPy (`np.where`) and converted to `NaN` prior to imputation.
2. **Missing Value Imputation:** Missing daily counts were zero-filled after auditing so raw completeness metrics remain preserved in `data_quality_audit`.
3. **Smoothing & Normalization:** Computed 7-day rolling averages (`cases_7d_avg`) to mitigate weekend reporting dips and normalized to `cases_per_100k` population for cross-country comparability.

---

## 3. Country-Level M&E Data Quality Audit

{df_to_markdown(audit_df)}

---

## 4. Forecasting Model Validation (Chronological 20% Holdout)

Each country's series was evaluated using a time-ordered 80/20 split (no random shuffling) comparing a **Naive Baseline (`lag_1`)** against a **scikit-learn `RandomForestRegressor`** trained on lag and calendar features.

{df_to_markdown(eval_df[['location', 'test_days', 'baseline_rmse', 'ml_rmse', 'baseline_mape', 'ml_mape', 'lower_rmse_model']])}

**Validation Takeaway:** The Naive Baseline achieved lower RMSE in **{base_wins}/{len(eval_df)}** countries (vs. **{rf_wins}/{len(eval_df)}** for Random Forest). Because the target is a heavily smoothed 7-day rolling average and the chronological test window captures lower post-peak regimes, lag-1 persistence is a strong benchmark. Any production deployment should evaluate differenced or multi-horizon models (7-day / 14-day ahead) before adopting tree-based ML over persistence.

---

*Full multi-sheet validation tables are available in [`reports/me_validation_report.xlsx`](me_validation_report.xlsx).*
"""

    MD_PATH.write_text(report_md, encoding="utf-8")
    print(f"Generated Excel validation report: {XLSX_PATH}")
    print(f"Generated 1-page audit report:     {MD_PATH}")


if __name__ == "__main__":
    generate_reports()