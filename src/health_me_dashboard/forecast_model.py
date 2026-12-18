import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error

DB_PATH = Path("data/processed/health_me.db")


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Percentage Error (%), ignoring zero-case days."""
    mask = y_true > 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def build_features(country_df: pd.DataFrame) -> pd.DataFrame:
    """Create time-series lag features from past 7-day average cases."""
    df = country_df.sort_values("date").copy()
    df["date_dt"] = pd.to_datetime(df["date"])

    # Trim trailing zero-reporting tail (when countries stopped daily reporting)
    non_zero_idx = df[df["cases_7d_avg"] > 0].index
    if len(non_zero_idx) > 0:
        df = df.loc[: non_zero_idx[-1]].copy()

    # Lag features: what were cases 1, 7, and 14 days ago?
    df["lag_1"] = df["cases_7d_avg"].shift(1)
    df["lag_7"] = df["cases_7d_avg"].shift(7)
    df["lag_14"] = df["cases_7d_avg"].shift(14)

    # Trend feature: 14-day rolling average (shifted by 1 to avoid data leakage)
    df["rolling_14d"] = df["cases_7d_avg"].shift(1).rolling(window=14).mean()

    # Calendar features
    df["day_of_week"] = df["date_dt"].dt.dayofweek
    df["month"] = df["date_dt"].dt.month

    return df.dropna().reset_index(drop=True)


def run_forecasting() -> None:
    print("1. Loading cleaned surveillance data from SQLite...")
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            "SELECT location, date, cases_7d_avg FROM daily_surveillance ORDER BY location, date",
            conn,
        )

    feature_cols = ["lag_1", "lag_7", "lag_14", "rolling_14d", "day_of_week", "month"]
    forecast_frames = []
    eval_rows = []

    print("2. Training Baseline vs. Random Forest models per country...")
    for country, group in df.groupby("location"):
        feat_df = build_features(group)

        # Chronological 80% train / 20% test split (never shuffle time-series data!)
        split_idx = int(len(feat_df) * 0.8)
        train_df = feat_df.iloc[:split_idx]
        test_df = feat_df.iloc[split_idx:].copy()

        X_train, y_train = train_df[feature_cols], train_df["cases_7d_avg"].values
        X_test, y_test = test_df[feature_cols], test_df["cases_7d_avg"].values

        # Model A: Naive Baseline (predicts today = yesterday's value, i.e., lag_1)
        baseline_pred = test_df["lag_1"].values

        # Model B: scikit-learn Random Forest Regressor
        model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        ml_pred = np.clip(model.predict(X_test), 0, None)  # Cases cannot be negative

        # Evaluate both models
        base_rmse = round(float(root_mean_squared_error(y_test, baseline_pred)), 2)
        ml_rmse = round(float(root_mean_squared_error(y_test, ml_pred)), 2)
        base_mape = round(safe_mape(y_test, baseline_pred), 2)
        ml_mape = round(safe_mape(y_test, ml_pred), 2)

        eval_rows.append(
            {
                "location": country,
                "test_days": len(test_df),
                "baseline_rmse": base_rmse,
                "ml_rmse": ml_rmse,
                "baseline_mape": base_mape,
                "ml_mape": ml_mape,
            }
        )

        # Save test-set predictions for plotting in Streamlit
        test_out = pd.DataFrame(
            {
                "location": country,
                "date": test_df["date"].values,
                "actual_cases_7d": np.round(y_test, 2),
                "baseline_pred": np.round(baseline_pred, 2),
                "ml_pred": np.round(ml_pred, 2),
            }
        )
        forecast_frames.append(test_out)

    eval_df = pd.DataFrame(eval_rows).sort_values("ml_mape")
    forecasts_df = pd.concat(forecast_frames, ignore_index=True)

    print("3. Saving forecasts and evaluation metrics to SQLite...")
    with sqlite3.connect(DB_PATH) as conn:
        forecasts_df.to_sql("model_forecasts", conn, if_exists="replace", index=False)
        eval_df.to_sql("model_evaluation", conn, if_exists="replace", index=False)

    print("\n--- Model Evaluation Summary (Test Set) ---")
    print(eval_df.to_string(index=False))
    print(f"\nDone! Saved {len(forecasts_df):,} forecast rows to {DB_PATH}.")


if __name__ == "__main__":
    run_forecasting()