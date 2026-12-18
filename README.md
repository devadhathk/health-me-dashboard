# Public Health Surveillance, Forecasting & M&E Dashboard

An end-to-end public health analytics and Monitoring & Evaluation (M&E) mini-project built with **Python, pandas, NumPy, SQLite (SQL), scikit-learn, Plotly, and Streamlit**.

The pipeline audits raw global surveillance records for real-world data quality issues, cleans and normalizes daily metrics into a relational SQLite database, benchmarks a machine learning forecasting model against a naive baseline across 10 countries, and serves an interactive dashboard for exploration.

![Dashboard Preview](docs/dashboard.png)


## Project Architecture

```text
Raw OWID CSV (~400k+ rows)
    │
    ▼  src/health_me_dashboard/etl_and_audit.py
M&E Data Quality Audit + Cleaning (pandas & NumPy)
    │
    ▼
SQLite Database (data/processed/health_me.db)
    ├── daily_surveillance   (cleaned counts, 7-day avg, per 100k)
    ├── data_quality_audit   (completeness %, missing & negative flags)
    ├── model_forecasts      (chronological test-set predictions)
    └── model_evaluation     (RMSE & MAPE per country)
    │
    ▼  src/health_me_dashboard/forecast_model.py
Baseline (Lag-1) vs. scikit-learn Random Forest
    │
    ▼  app/dashboard.py
Interactive Streamlit + Plotly Dashboard
```

## Key Features

- **M&E Data Quality Audit:** Filters out aggregate rows (`OWID_*` entries like *World* and *Asia*), logs missing days and negative reporting corrections *before* cleaning, and calculates reporting completeness percentage per country.
- **Standardized Surveillance Metrics:** Replaces negative corrections with `NaN`/zero-fill, computes 7-day rolling averages to smooth weekend reporting dips, and normalizes counts per 100,000 population across 10 countries (*India, Kenya, Nigeria, Ethiopia, Vietnam, Indonesia, Brazil, Peru, United States, United Kingdom*).
- **Chronological Forecasting & Evaluation:** Uses an 80/20 time-ordered split (no random shuffling to prevent data leakage) with lag features (`lag_1`, `lag_7`, `lag_14`), a shifted 14-day rolling trend, and calendar features. Benchmarks a `RandomForestRegressor` against a Naive Baseline (`lag_1`) using **RMSE** and **MAPE**.
- **Interactive Dashboard:** Country filter, KPI cards with baseline-vs-ML error deltas, toggleable historical trend chart (7-day avg vs. per 100k), forecast comparison plot, and tabbed views for full model evaluation and M&E audit tables.

## Key Modeling Insight

Benchmarking against a naive persistence baseline (`lag_1`) highlights an important time-series lesson: on a heavily smoothed 7-day rolling average where consecutive days overlap, simple lag-1 persistence is a strong baseline. Combined with post-peak regime shifts during the chronological test period, a tree-based model like Random Forest can underperform persistence on raw magnitude—demonstrating why rigorous baseline comparison and error auditing matter before deploying forecasting models in public health settings.

## M&E Deliverables

- **1-Page Audit Report:** [`reports/audit_report.md`](reports/audit_report.md) — summarizes pre-cleaning completeness, anomalies fixed, and model validation takeaways.
- **Excel Validation Workbook:** [`reports/me_validation_report.xlsx`](reports/me_validation_report.xlsx) — 5-sheet formatted workbook (Executive Summary, Data Quality Audit, Model Evaluation, Country Summary, Monthly Clean Data) generated via `src/health_me_dashboard/generate_reports.py`.

## Project Structure

```text
health-me-dashboard/
├── app/
│   └── dashboard.py
├── data/
│   ├── processed/
│   │   └── health_me.db
│   └── raw/                  # gitignored; ~90 MB source CSV
├── src/
│   └── health_me_dashboard/
│       ├── etl_and_audit.py
│       └── forecast_model.py
├── pyproject.toml
└── uv.lock
```

## How to Run Locally

**Prerequisites:** Python and [`uv`](https://docs.astral.sh/uv/).

1. Clone the repository and install dependencies:
   ```bash
   git clone [https://github.com/devadhathk/health-me-dashboard.git](https://github.com/devadhathk/health-me-dashboard.git)
   cd health-me-dashboard
   uv sync
   ```

2. Launch the dashboard directly (uses the bundled `health_me.db`):
   ```bash
   uv run streamlit run app/dashboard.py
   ```

3. *(Optional)* Rebuild the database from the raw dataset:
   ```bash
   mkdir -p data/raw
   curl -L "[https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv](https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv)" -o data/raw/owid-covid-data.csv
   uv run python src/health_me_dashboard/etl_and_audit.py
   uv run python src/health_me_dashboard/forecast_model.py
   ```

## Data Source

- **Dataset:** Our World in Data (OWID) COVID-19 dataset archive (`owid/covid-19-data`), compiled from World Health Organization (WHO) reporting and UN population data (through August 2024).
- **License:** Creative Commons BY (CC BY 4.0).

## Next Improvements

- Add a multi-step direct forecasting horizon (e.g., 7-day and 14-day ahead predictions) alongside seasonal/differenced models such as SARIMAX or gradient boosting on first differences.
- Integrate regional or district-level vector-borne disease surveillance (Dengue/Malaria) for multi-disease M&E monitoring.