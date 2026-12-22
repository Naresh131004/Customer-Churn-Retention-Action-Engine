import joblib
import pandas as pd
import streamlit as st

# 1. Configure the page
st.set_page_config(page_title="Customer Churn & Retention Engine", page_icon="📊", layout="centered")
st.title("📊 Customer Churn & Retention Action Engine")
st.write("Adjust a customer's details below to predict their **churn risk** and see **recommended retention actions**.")

# 2. Load the saved ML pipeline (cached so it only loads once into RAM!)
@st.cache_resource
def load_model():
    return joblib.load("models/churn_model.joblib")

model = load_model()

# 3. Sidebar for the decision threshold (business tuning!)
st.sidebar.header("⚙️ Business Settings")
threshold = st.sidebar.slider(
    "Alert Threshold (Risk %)",
    min_value=10,
    max_value=80,
    value=50,
    step=5,
    help="Lower this if losing a customer is very expensive and you want to catch more at-risk users."
)

# 4. Input form for key customer features
col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (months with company)", 0, 72, 6)
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=75.0, step=1.0)
    internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])

with col2:
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    )
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])

# Automatically calculate TotalCharges (keeps inputs consistent with training data)
total_charges = round(tenure * monthly_charges, 2)

# 5. Build a single-row DataFrame matching the EXACT columns used in training
input_data = pd.DataFrame([{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": tenure,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": tech_support,
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
}])

# 6. Predict button
if st.button("🔍 Predict Churn Risk", type="primary"):
    risk_proba = model.predict_proba(input_data)[0][1]
    risk_pct = risk_proba * 100

    st.subheader(f"Estimated Churn Risk: **{risk_pct:.1f}%**")
    st.progress(min(max(risk_proba, 0.0), 1.0))

    if risk_pct >= threshold:
        st.error(f"🚨 **HIGH RISK** (Above your {threshold}% alert threshold) — Take action!")
        st.markdown("**Recommended Retention Actions:**")
        if contract == "Month-to-month":
            st.write("- Offer a **1-year contract discount** (our SQL analysis showed Month-to-month churns at **42.71%** vs. **11.27%** for One year).")
        if tech_support == "No" and internet_service != "No":
            st.write("- Offer **3 months of free Tech Support** to improve customer experience.")
        if monthly_charges > 70:
            st.write("- Review their plan and offer a **targeted $10–$15/month loyalty credit**.")
        if payment_method == "Electronic check":
            st.write("- Suggest switching to **auto-pay (Bank transfer / Credit card)** with a small one-time cashback.")
    else:
        st.success(f"✅ **LOW RISK** (Below your {threshold}% alert threshold) — Keep delivering great service!")
