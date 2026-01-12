import pandas as pd
import streamlit as st
import os
import joblib

st.set_page_config(page_title="Loan Approval Checker", page_icon="🏦")
st.title("🏦 Loan Approval Checker")


MODEL_PATH = "loan_model.joblib"

if not os.path.exists(MODEL_PATH):
    st.warning("The system is initializing, please wait")
    st.error("The model file was not found.")
    st.stop()


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


model = load_model(MODEL_PATH)

with st.form("loan_form"):
    st.subheader("Loan Application Details")

    applicant_income = st.number_input("Applicant Income", min_value=0.0, value=5000.0)
    coapplicant_income = st.number_input("Coapplicant Income", min_value=0.0, value=0.0)
    loan_amount = st.number_input("Loan Amount", min_value=0.0, value=150.0)
    loan_term = st.number_input("Term (months)", min_value=1.0, value=360.0)

    credit_history = st.selectbox("Credit History", options=[1, 0],
                                  format_func=lambda x: "Exists (1)" if x == 1 else "No (0)")

    married = st.selectbox("Marital Status", options=["Yes", "No"])
    education = st.selectbox("Education", options=["Graduate", "Not Graduate"])

    submitted = st.form_submit_button("Check Eligibility")

if submitted:
    married_val = 1 if married == "Yes" else 0
    edu_val = 1 if education == "Graduate" else 0

    X_input = pd.DataFrame([{
        'ApplicantIncome': float(applicant_income),
        'CoapplicantIncome': float(coapplicant_income),
        'LoanAmount': float(loan_amount),
        'Loan_Amount_Term': float(loan_term),
        'Credit_History': int(credit_history),
        'Married': int(married_val),
        'Education': int(edu_val)
    }])

    prediction = model.predict(X_input)
    ''' Bonus - probability (%) '''
    probability = model.predict_proba(X_input)[0][1]

    if prediction[0] == 1:
        st.success(f"✅ Approved! (Confidence: {probability:.2%})")
    else:
        st.error(f"❌ Not Approved. (Confidence: {1 - probability:.2%})")