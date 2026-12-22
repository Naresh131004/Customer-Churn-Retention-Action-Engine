# Customer Churn Prediction & Retention Action Engine

An end-to-end Machine Learning web application that predicts customer churn risk and recommends targeted retention actions. Built with CPU-friendly tools optimized for an 8 GB RAM laptop.

## Problem Statement
Acquiring a new customer is typically far more expensive than retaining an existing one. This project identifies customers who are likely to cancel their subscription and translates predictions into actionable retention suggestions using a configurable business risk threshold.

## Key Insights from SQL Analysis
Using SQLite (`data/churn.db`) on the IBM Telco Customer Churn dataset (7,043 records):
- **Overall Churn Rate:** 26.54% (1,869 churned vs. 5,174 retained)
- **Contract Type:** Month-to-month customers churned at **42.71%** (1,655 customers), compared to **11.27%** (One year) and **2.83%** (Two year).
- **Billing & Tenure:** Churned customers paid **$74.44/month** on average (vs. **$61.27** retained) and stayed **17.98 months** on average (vs. **37.57 months** retained).

## Data Cleaning
- Identified 11 hidden missing values (`" "`) in `TotalCharges`.
- Confirmed all 11 rows had `tenure = 0` (brand-new customers) and imputed `TotalCharges = 0`.
- Dropped `customerID` and encoded `Churn` as binary (`1` = Yes, `0` = No).

## Model Comparison (80/20 Stratified Test Split)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Selected)** | **0.8055** | **0.6572** | **0.5588** | **0.6040** | **0.8421** | **0.08s** |
| Random Forest | 0.8070 | 0.6821 | 0.5107 | 0.5841 | 0.8414 | 0.44s |
| HistGradientBoosting | 0.7821 | 0.6070 | 0.5080 | 0.5531 | 0.8317 | 0.38s |

Logistic Regression achieved the highest **ROC-AUC (0.8421)**, **Recall (0.5588)**, and **F1 (0.6040)** in just **0.08s**, making it the most accurate, fast, and interpretable choice for production.
