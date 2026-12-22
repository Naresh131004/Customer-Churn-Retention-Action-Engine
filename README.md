cat << 'EOF' > README.md
# Customer Churn Prediction & Retention Action Engine

An end-to-end, CPU-friendly Machine Learning web application that predicts customer churn probability, explains the primary statistical drivers behind churn risk, and recommends targeted retention actions using a configurable business alert threshold.

Designed and built to run efficiently on a **8 GB RAM, CPU-only Ubuntu laptop** (AMD Ryzen 3 7320U, no GPU required).

---

## Executive Summary
Acquiring a new customer is generally more expensive than retaining an existing one. Instead of stopping at a static Jupyter Notebook accuracy score, this project implements a complete workflow:
1. **Data Engineering:** Ingests the raw IBM Telco Customer Churn CSV (7,043 rows) into a **SQLite database** (`data/churn.db`).
2. **SQL & Data Quality Analysis:** Identifies key churn cohorts via SQL queries and resolves 11 hidden missing values in `TotalCharges`.
3. **Modeling & Evaluation:** Compares three CPU-friendly algorithms using a leak-free Scikit-learn `Pipeline` on an 80/20 stratified split.
4. **Explainability & Business UI:** Visualizes the winning Logistic Regression model's Confusion Matrix, ROC Curve, and feature coefficients, and deploys an interactive **Streamlit** dashboard with an adjustable risk threshold slider and tailored retention actions.

---

## Key Insights from SQL Analysis (`src/sql_analysis.py`)
Running cohort queries against the `customers` table in `data/churn.db` revealed:

- **Overall Churn Distribution:**
  - **Retained (`No`):** 5,174 customers (**73.46%**)
  - **Churned (`Yes`):** 1,869 customers (**26.54%**)
- **Contract Type Impact:**
  - **Month-to-month:** 3,875 total | 1,655 churned (**42.71%** churn rate)
  - **One year:** 1,473 total | 166 churned (**11.27%** churn rate)
  - **Two year:** 1,695 total | 48 churned (**2.83%** churn rate)
- **Billing & Tenure Gap:**
  - **Churned customers:** Avg monthly charge **$74.44** | Avg tenure **17.98 months**
  - **Retained customers:** Avg monthly charge **$61.27** | Avg tenure **37.57 months**

---

## Data Cleaning (`src/clean_data.py`)
- Converted `TotalCharges` from string (`" "`) to numeric (`float64`), uncovering **11 hidden missing values**.
- Confirmed all 11 rows had `tenure = 0` (brand-new customers not yet billed) and imputed `TotalCharges = 0`.
- Dropped `customerID` (non-predictive identifier) and encoded `Churn` as binary (`1` = Yes, `0` = No).
- Saved the cleaned table back into SQLite as `customers_clean` with **0 missing values**.

---

## Model Comparison (`src/train_models.py`)
All preprocessing (`StandardScaler` for numeric columns, `OneHotEncoder(handle_unknown="ignore")` for categorical columns) is bundled inside a Scikit-learn `Pipeline` to prevent data leakage. Models were evaluated on an **80/20 stratified split** (`5,634` train / `1,409` test, `random_state=42`):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Selected)** | **0.8055** | **0.6572** | **0.5588** | **0.6040** | **0.8421** | **0.08s** |
| Random Forest | 0.8070 | 0.6821 | 0.5107 | 0.5841 | 0.8414 | 0.44s |
| HistGradientBoosting | 0.7821 | 0.6070 | 0.5080 | 0.5531 | 0.8317 | 0.38s |

**Why Logistic Regression was selected:**
It achieved the highest **ROC-AUC (0.8421)**, **Recall (0.5588)**, and **F1-Score (0.6040)** while training in just **0.08 seconds**—over 5x faster than Random Forest—and remains transparent and interpretable through its coefficients.

---

## Statistical View & Error Analysis

![Logistic Regression Statistical View](screenshot/logreg_statistical_view.png)

- **Confusion Matrix (Test Set, n = 1,409):**
  - **True Negatives (926):** Retained customers correctly predicted to stay.
  - **False Positives (109):** Retained customers falsely flagged as at-risk.
  - **False Negatives (165):** Churned customers missed at the default `50%` threshold.
  - **True Positives (209):** Churned customers correctly caught.
- **ROC Curve:** Bows well above the random-guess diagonal (`AUC = 0.50`), achieving **`AUC = 0.8421`**.
- **Top 12 Predictors (Log-Odds Impact):**
  - **Red bars (increase churn risk):** `InternetService_Fiber optic`, `Contract_Month-to-month`, and `TotalCharges`.
  - **Green bars (reduce churn risk):** `tenure` (strongest retention signal), `Contract_Two year`, `InternetService_DSL`, `MonthlyCharges`, `PaperlessBilling_No`, and `No internet service` indicators.
  - *Note:* `MonthlyCharges` and `TotalCharges` show opposite signs when modeled alongside `tenure` due to multicollinearity between the three variables; feature coefficients reflect statistical association, not proven causation.

---

## Application Screenshots

### 1. Customer Input Interface (Front Face)
![Customer Churn & Retention Action Engine Input Interface](screenshot/app_screenshot.png)
*Interactive Streamlit dashboard allowing users to adjust customer profile inputs (`Tenure`, `Contract Type`, `Monthly Charges`, `Internet Service`, `Payment Method`, `Tech Support`, `Online Security`, `Paperless Billing`) and tune the **Alert Threshold (Risk %)** in the sidebar.*

### 2. Prediction & Retention Recommendation Output
![Customer Churn & Retention Action Engine Output Result](screenshot/app_screenshot_1.png)
*Displays the predicted churn probability, risk classification against the chosen business threshold, and targeted retention recommendations (such as contract upgrade incentives, free tech support, loyalty credits, or auto-pay migration).*

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://naresh-churn-retention-engine.streamlit.app/)

**Live Demo:** https://naresh-churn-retention-engine.streamlit.app/

---

## Project Structure
```text
churn-retention-engine/
├── data/
│   ├── telco_churn.csv              # Raw IBM Telco Customer Churn dataset
│   └── churn.db                     # SQLite DB (customers & customers_clean tables)
├── models/
│   └── churn_model.joblib           # Saved Scikit-learn Pipeline (preprocessor + model)
├── screenshot/
│   ├── app_screenshot.png           # App front face (input interface)
│   ├── app_screenshot_1.png         # App output result (risk & recommendations)
│   └── logreg_statistical_view.png  # Confusion Matrix, ROC Curve & Top 12 Coefficients
├── src/
│   ├── load_to_db.py                # Loads CSV into SQLite
│   ├── sql_analysis.py              # Runs SQL churn cohort queries
│   ├── clean_data.py                # Cleans hidden missing values & saves customers_clean
│   ├── train_models.py              # Trains/compares 3 models & saves winner
│   ├── generate_logreg_stats.py     # Generates statistical performance chart
│   └── app.py                       # Streamlit web application
├── .gitignore
├── requirements.txt
└── README.md


