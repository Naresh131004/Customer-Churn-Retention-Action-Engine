import sqlite3
import pandas as pd

# 1. Read the CSV file into a pandas DataFrame (like an Excel sheet in memory)
csv_path = "data/telco_churn.csv"
df = pd.read_csv(csv_path)

# 2. Connect to SQLite (this creates the database file if it doesn't exist yet)
db_path = "data/churn.db"
conn = sqlite3.connect(db_path)

# 3. Save the table into SQLite under the name 'customers'
df.to_sql("customers", conn, if_exists="replace", index=False)

# 4. Run a quick SQL query to verify it worked
query = "SELECT COUNT(*) AS total_rows FROM customers;"
result = pd.read_sql_query(query, conn)
print("Successfully loaded data into SQLite!")
print(result)

# 5. Close the connection cleanly
conn.close()

