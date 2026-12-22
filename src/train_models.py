import sqlite3
import time
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# 1. Load our clean data from SQLite
conn = sqlite3.connect("data/churn.db")
df = pd.read_sql_query("SELECT * FROM customers_clean", conn)
conn.close()

# 2. Separate features (X = clues) and target (y = answer: 0 or 1)
X = df.drop(columns=["Churn"])
y = df["Churn"]

# 3. Identify numeric columns vs text (categorical) columns
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()

# 4. Split into 80% Training and 20% Testing (stratify keeps the 26.5% churn ratio equal in both!)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training rows: {len(X_train)} | Testing rows: {len(X_test)}\n")

# 5. Preprocessing recipe:
#    - Scale numbers so big values (TotalCharges) don't overpower small ones (SeniorCitizen)
#    - Turn text categories into 0/1 columns (One-Hot Encoding)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ]
)

# 6. Define our 3 CPU-friendly models
models = {
    "Logistic Regression (Baseline)": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=200, max_depth=6, random_state=42),
}

# 7. Train, time, and evaluate each model
results = []
best_model_name = None
best_auc = 0
best_pipeline = None

for name, model in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    
    start = time.time()
    pipe.fit(X_train, y_train)
    train_time = time.time() - start
    
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    
    auc = roc_auc_score(y_test, y_proba)
    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1": round(f1_score(y_test, y_pred), 4),
        "ROC_AUC": round(auc, 4),
        "Time_sec": round(train_time, 2),
    })
    
    if auc > best_auc:
        best_auc = auc
        best_model_name = name
        best_pipeline = pipe

# 8. Show the comparison table
results_df = pd.DataFrame(results).sort_values(by="ROC_AUC", ascending=False)
print("--- MODEL COMPARISON (Test Set) ---")
print(results_df.to_string(index=False))

# 9. Save the winning pipeline (preprocessor + model together!) so we never have to retrain
model_path = "models/churn_model.joblib"
joblib.dump(best_pipeline, model_path)
print(f"\nWinner: {best_model_name} (ROC-AUC = {best_auc:.4f})")
print(f"Saved complete pipeline to: {model_path}")
