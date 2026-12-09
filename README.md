# Consumption-Anomaly-Fraud-Detection-Pipeline-kWh-
This project implements an end-to-end Python pipeline designed to detect consumption drops and statistical anomalies in utility/energy accounts (`kWh`). It compares current billing periods against seasonal account-level historical baselines and route-level benchmarks, exporting an actionable multi-sheet Excel audit report.
## 1. DATA INGESTION % NORMALIZATION
Load and normalize data: Reads storical and current period files in xlsx, xls or csv format.
Standarizes column names via configurable mapping dictionary and consolidates duplicate columns when multiple aliases map to the same field.
Normalize billing periods and aggregates records at the account, year and month level.
## 2. HISTORICAL BASELINE MODELING
Filter out audited years from the historical dataset to prevent data leakage. 
Computes seasonal statistics per account and month (mean, std, min, max and historical month count) 
Build a route level monthly reference profile for each account and month. 
## 3. STATISTICAL RULES, MACHINE LEARNING & RISK SCORING (ANALYZE FRAUD) 
Computes a variance floored Zscore to prevent division by near zero standard desviation on steady consumption accounts 
Evaluates domain specific anomaly flags: sharp consumption drps, near zero readings on previously active accounts, unusually gigh consumption on new accounts, and statistically significant drops. 
Runs isolation forest
## 4. CHURN AND NEW ACCOUNT TRACKING 
## 5. MULTI SHEET EXCEL REPORTING 

## Tech Stack
- Language: Python 3.10+
- Data Processing:** `pandas`, `numpy`
- Machine Learning:** `scikit-learn` (`IsolationForest`)
- Reporting:** `openpyxl`

