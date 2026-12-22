import sqlite3
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc

# 1. Load cleaned data and saved Logistic Regression pipeline
conn = sqlite3.connect("data/churn.db")
df = pd.read_sql_query("SELECT * FROM customers_clean", conn)
conn.close()

X = df.drop(columns=["Churn"])
y = df["Churn"]

# Use the exact same 80/20 stratified split as train_models.py
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline = joblib.load("models/churn_model.joblib")
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

# 2. Extract feature names and Logistic Regression coefficients
preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]
feature_names = preprocessor.get_feature_names_out()
coefs = model.coef_[0]

coef_df = pd.DataFrame({"feature": feature_names, "coef": coefs})
coef_df["abs_coef"] = coef_df["coef"].abs()
top_coefs = coef_df.sort_values("abs_coef", ascending=False).head(12).sort_values("coef")

# 3. Build a clean 3-panel statistical figure
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
fig.suptitle("Logistic Regression — Statistical Performance & Feature Impact", fontsize=15, fontweight="bold")

# Panel A: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Stayed (0)", "Churned (1)"])
disp.plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title("Confusion Matrix (Test Set: n=1,409)")

# Panel B: ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
axes[1].plot(fpr, tpr, color="#2563eb", lw=2.5, label=f"Logistic Regression (AUC = {roc_auc:.4f})")
axes[1].plot([0, 1], [0, 1], color="gray", lw=1.2, linestyle="--", label="Random Guess (AUC = 0.50)")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate (Recall)")
axes[1].set_title("ROC Curve")
axes[1].legend(loc="lower right")
axes[1].grid(alpha=0.3)

# Panel C: Top 12 Coefficients (Statistical Weights)
colors = ["#ef4444" if c > 0 else "#10b981" for c in top_coefs["coef"]]
clean_labels = [f.replace("num__", "").replace("cat__", "") for f in top_coefs["feature"]]
axes[2].barh(clean_labels, top_coefs["coef"], color=colors)
axes[2].axvline(0, color="black", lw=0.8)
axes[2].set_xlabel("Coefficient (Log-Odds Impact)")
axes[2].set_title("Top 12 Predictors\n(Red = Increases Churn | Green = Reduces Churn)")
axes[2].grid(axis="x", alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.93])
out_path = "screenshot/logreg_statistical_view.png"
plt.savefig(out_path, dpi=150)
print(f"Saved statistical plot to: {out_path}")
