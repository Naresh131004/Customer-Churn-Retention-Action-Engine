import sqlite3
import pandas as pd

# 1. Load raw data from our SQLite database
conn = sqlite3.connect("data/churn.db")
df = pd.read_sql_query("SELECT * FROM customers", conn)

print("--- BEFORE CLEANING ---")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("Data type of TotalCharges:", df["TotalCharges"].dtype)

# 2. Convert TotalCharges to numbers; blank spaces (" ") become NaN (missing)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# 3. Check how many sneaky missing values we just uncovered!
missing_count = df["TotalCharges"].isna().sum()
print(f"Missing values found in TotalCharges: {missing_count}")

# 4. Show those rows so we can see WHY they are missing
print("\nRows with missing TotalCharges (notice their tenure!):")
print(df[df["TotalCharges"].isna()][["customerID", "tenure", "MonthlyCharges", "TotalCharges"]])

# 5. Fix them smartly: tenure is 0 (brand-new customers), so TotalCharges = 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# 6. Drop customerID because an ID number doesn't predict whether someone leaves
df = df.drop(columns=["customerID"])

# 7. Convert our target column 'Churn' from text ('Yes'/'No') to numbers (1/0)
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

print("\n--- AFTER CLEANING ---")
print("Data type of TotalCharges:", df["TotalCharges"].dtype)
print("Total missing values in entire table:", df.isna().sum().sum())
print("Churn values now:", df["Churn"].unique())

# 8. Save the clean table back into SQLite as 'customers_clean'
df.to_sql("customers_clean", conn, if_exists="replace", index=False)
print("\nSaved cleaned data to SQLite table: 'customers_clean'")

conn.close()
