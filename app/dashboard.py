import sqlite3
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DB_PATH = Path("data/processed/health_me.db")

st.set_page_config(
    page_title="Public Health M&E & Forecasting Dashboard",
    page_icon="🩺",
    layout="wide",
)


@st.cache_data
def load_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all four tables from SQLite (cached so filters stay instant)."""
    with sqlite3.connect(DB_PATH) as conn:
        surveillance = pd.read_sql_query("SELECT * FROM daily_surveillance", conn)
        audit = pd.read_sql_query("SELECT * FROM data_quality_audit", conn)
        forecasts = pd.read_sql_query("SELECT * FROM model_forecasts", conn)
        evaluation = pd.read_sql_query("SELECT * FROM model_evaluation", conn)

    surveillance["date"] = pd.to_datetime(surveillance["date"])
    forecasts["date"] = pd.to_datetime(forecasts["date"])
    return surveillance, audit, forecasts, evaluation


if not DB_PATH.exists():
    st.error(f"Database not found at `{DB_PATH}`. Run `etl_and_audit.py` and `forecast_model.py` first.")
    st.stop()

surveillance_df, audit_df, forecasts_df, eval_df = load_tables()

# --- Sidebar Controls ---
st.sidebar.header("Dashboard Filters")
countries = sorted(surveillance_df["location"].unique())
default_idx = countries.index("India") if "India" in countries else 0
selected_country = st.sidebar.selectbox("Select Country", countries, index=default_idx)

metric_choice = st.sidebar.radio(
    "Historical Trend Metric",
    options=["7-Day Avg Cases", "Cases per 100k Population"],
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Data Source: Our World in Data (WHO COVID-19 Archive). "
    "Pipeline: pandas/NumPy → SQLite → scikit-learn → Streamlit."
)

# Filter data for selected country
c_surv = surveillance_df[surveillance_df["location"] == selected_country]
c_fcst = forecasts_df[forecasts_df["location"] == selected_country]
c_audit = audit_df[audit_df["location"] == selected_country].iloc[0]
c_eval = eval_df[eval_df["location"] == selected_country].iloc[0]

# --- Header ---
st.title("Public Health Surveillance, Forecasting & M&E Dashboard")
st.markdown(f"**Selected Region:** `{selected_country}` | **Reporting Window:** `{c_audit['start_date']}` to `{c_audit['end_date']}`")

# --- KPI Cards ---
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Peak 7-Day Avg Cases",
        value=f"{c_surv['cases_7d_avg'].max():,.1f}",
    )

with col2:
    st.metric(
        label="M&E Data Completeness",
        value=f"{c_audit['completeness_pct']:.2f}%",
        delta=f"{int(c_audit['negative_anomalies'])} negative anomalies fixed",
        delta_color="off",
    )

with col3:
    rmse_diff = round(c_eval["ml_rmse"] - c_eval["baseline_rmse"], 2)
    st.metric(
        label="Random Forest RMSE",
        value=f"{c_eval['ml_rmse']:,.2f}",
        delta=f"{rmse_diff:+,.2f} vs Baseline",
        delta_color="inverse",  # Lower error is better (green)
    )

with col4:
    mape_diff = round(c_eval["ml_mape"] - c_eval["baseline_mape"], 2)
    st.metric(
        label="Random Forest MAPE",
        value=f"{c_eval['ml_mape']:.2f}%",
        delta=f"{mape_diff:+.2f}% vs Baseline",
        delta_color="inverse",
    )

st.markdown("---")

# --- Chart 1: Forecast vs Actual (Test Set) ---
st.subheader(f"Forecast vs. Actual Cases — {selected_country} (Test Set)")

fig_fcst = go.Figure()
fig_fcst.add_trace(
    go.Scatter(
        x=c_fcst["date"],
        y=c_fcst["actual_cases_7d"],
        mode="lines",
        name="Actual (7-Day Avg)",
        line=dict(color="#1f77b4", width=2.5),
    )
)
fig_fcst.add_trace(
    go.Scatter(
        x=c_fcst["date"],
        y=c_fcst["ml_pred"],
        mode="lines",
        name="Random Forest Forecast",
        line=dict(color="#ff7f0e", width=2, dash="dash"),
    )
)
fig_fcst.add_trace(
    go.Scatter(
        x=c_fcst["date"],
        y=c_fcst["baseline_pred"],
        mode="lines",
        name="Naive Baseline (Lag-1)",
        line=dict(color="#7f7f7f", width=1.5, dash="dot"),
    )
)
fig_fcst.update_layout(
    xaxis_title="Date",
    yaxis_title="7-Day Rolling Average Cases",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=20, r=20, t=30, b=20),
)
st.plotly_chart(fig_fcst, use_container_width=True)

# --- Chart 2: Full Historical Surveillance Trend ---
st.subheader(f"Historical Surveillance Trend — {selected_country}")

y_col = "cases_7d_avg" if metric_choice == "7-Day Avg Cases" else "cases_per_100k"
fig_hist = px.area(
    c_surv,
    x="date",
    y=y_col,
    labels={"date": "Date", y_col: metric_choice},
    color_discrete_sequence=["#2ca02c"],
)
fig_hist.update_layout(
    hovermode="x unified",
    margin=dict(l=20, r=20, t=20, b=20),
)
st.plotly_chart(fig_hist, use_container_width=True)

st.markdown("---")

# --- Bottom Tables: Model Evaluation & M&E Data Audit ---
tab1, tab2 = st.tabs(["📊 Model Evaluation (All Countries)", "🔍 M&E Data Quality Audit"])

with tab1:
    st.caption("Comparison of Naive Baseline (Lag-1) vs. scikit-learn Random Forest on the chronological 20% test set.")
    st.dataframe(eval_df, use_container_width=True, hide_index=True)

with tab2:
    st.caption("Pre-cleaning audit of raw OWID surveillance records across all 10 monitored countries.")
    st.dataframe(audit_df, use_container_width=True, hide_index=True)