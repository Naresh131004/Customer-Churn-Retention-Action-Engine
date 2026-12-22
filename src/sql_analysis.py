import sqlite3
import pandas as pd

# Connect to our SQLite database
conn = sqlite3.connect("data/churn.db")

# Query 1: Overall Churn Rate (How many customers left vs stayed?)
q1 = """
SELECT 
    Churn,
    COUNT(*) AS customer_count,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM customers), 2) AS percentage
FROM customers
GROUP BY Churn;
"""
print("--- 1. Overall Churn Breakdown ---")
print(pd.read_sql_query(q1, conn), "\n")

# Query 2: Churn Rate by Contract Type
q2 = """
SELECT 
    Contract,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS churn_rate_pct
FROM customers
GROUP BY Contract
ORDER BY churn_rate_pct DESC;
"""
print("--- 2. Churn Rate by Contract Type ---")
print(pd.read_sql_query(q2, conn), "\n")

# Query 3: Average Monthly Bill (Churned vs Retained)
q3 = """
SELECT 
    Churn,
    ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charge,
    ROUND(AVG(tenure), 2) AS avg_tenure_months
FROM customers
GROUP BY Churn;
"""
print("--- 3. Avg Bill & Tenure (Stayed vs Left) ---")
print(pd.read_sql_query(q3, conn), "\n")

conn.close()
