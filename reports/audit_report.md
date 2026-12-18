# Public Health Surveillance M&E Data Quality & Validation Report

**Date:** 2026-12-18 | **Dataset:** Our World in Data (WHO COVID-19 Archive) | **Scope:** 10 Countries (16,748 daily records)

---

## 1. Executive Summary

Before modeling or dashboard reporting, raw daily surveillance records were audited for structural and reporting anomalies. Across the 10 monitored countries, average raw reporting completeness was **97.31%**, with **450 missing daily case records** and **0 negative reporting corrections** identified and cleaned prior to SQLite storage.

* **Lowest pre-cleaning completeness:** `United States` (73.60%, 442 missing days).
* **Highest negative anomaly count:** `United States` (0 negative daily case entries).
* **Aggregate exclusion:** All non-country aggregate rows (`OWID_*`, e.g., *World*, *Asia*) were excluded to prevent double-counting.

---

## 2. Cleaning & Validation Rules Applied

1. **Anomaly Flagging:** Negative daily `new_cases` and `new_deaths` (retrospective data corrections) were flagged via NumPy (`np.where`) and converted to `NaN` prior to imputation.
2. **Missing Value Imputation:** Missing daily counts were zero-filled after auditing so raw completeness metrics remain preserved in `data_quality_audit`.
3. **Smoothing & Normalization:** Computed 7-day rolling averages (`cases_7d_avg`) to mitigate weekend reporting dips and normalized to `cases_per_100k` population for cross-country comparability.

---

## 3. Country-Level M&E Data Quality Audit

| location | start_date | end_date | total_days | missing_new_cases | negative_anomalies | completeness_pct | validation_status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| United States | 2020-01-05 | 2024-08-04 | 1674 | 442 | 0 | 73.60 | REVIEW (<95%) |
| India | 2020-01-05 | 2024-08-12 | 1682 | 8 | 0 | 99.52 | PASS (>=95%) |
| Brazil | 2020-01-05 | 2024-08-04 | 1674 | 0 | 0 | 100.00 | PASS (>=95%) |
| Ethiopia | 2020-01-05 | 2024-08-04 | 1674 | 0 | 0 | 100.00 | PASS (>=95%) |
| Indonesia | 2020-01-05 | 2024-08-04 | 1674 | 0 | 0 | 100.00 | PASS (>=95%) |
| Kenya | 2020-01-05 | 2024-08-04 | 1674 | 0 | 0 | 100.00 | PASS (>=95%) |
| Nigeria | 2020-01-05 | 2024-08-04 | 1674 | 0 | 0 | 100.00 | PASS (>=95%) |
| Peru | 2020-01-05 | 2024-08-04 | 1674 | 0 | 0 | 100.00 | PASS (>=95%) |
| United Kingdom | 2020-01-05 | 2024-08-04 | 1674 | 0 | 0 | 100.00 | PASS (>=95%) |
| Vietnam | 2020-01-05 | 2024-08-04 | 1674 | 0 | 0 | 100.00 | PASS (>=95%) |

---

## 4. Forecasting Model Validation (Chronological 20% Holdout)

Each country's series was evaluated using a time-ordered 80/20 split (no random shuffling) comparing a **Naive Baseline (`lag_1`)** against a **scikit-learn `RandomForestRegressor`** trained on lag and calendar features.

| location | test_days | baseline_rmse | ml_rmse | baseline_mape | ml_mape | lower_rmse_model |
| --- | --- | --- | --- | --- | --- | --- |
| United States | 244 | 2,797.43 | 3,705.05 | 2.07 | 5.56 | Naive Baseline |
| Brazil | 244 | 2,048.67 | 2,533.48 | 5.92 | 21.18 | Naive Baseline |
| Vietnam | 276 | 114.97 | 254.98 | 9.50 | 23.26 | Naive Baseline |
| United Kingdom | 332 | 77.22 | 151.59 | 2.37 | 26.10 | Naive Baseline |
| India | 334 | 30.11 | 64.92 | 8.48 | 49.67 | Naive Baseline |
| Ethiopia | 331 | 0.66 | 0.92 | 14.84 | 56.64 | Naive Baseline |
| Nigeria | 290 | 4.27 | 4.61 | 78.08 | 146.24 | Naive Baseline |
| Peru | 327 | 83.38 | 103.03 | 8.82 | 151.40 | Naive Baseline |
| Indonesia | 332 | 17.98 | 22.15 | 18.09 | 176.43 | Naive Baseline |
| Kenya | 331 | 0.20 | 3.26 | 18.48 | 510.44 | Naive Baseline |

**Validation Takeaway:** The Naive Baseline achieved lower RMSE in **10/10** countries (vs. **0/10** for Random Forest). Because the target is a heavily smoothed 7-day rolling average and the chronological test window captures lower post-peak regimes, lag-1 persistence is a strong benchmark. Any production deployment should evaluate differenced or multi-horizon models (7-day / 14-day ahead) before adopting tree-based ML over persistence.

---

*Full multi-sheet validation tables are available in [`reports/me_validation_report.xlsx`](me_validation_report.xlsx).*
