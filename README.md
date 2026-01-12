# Project_1---Loan-Approval-Checker

Loan Eligibility Predictor 🏦
An end-to-end Machine Learning application designed to predict whether a loan application will be approved or denied based on user financial data.

🚀 Overview:
This project demonstrates a full ML lifecycle:

Training: Processes historical data and trains an SVC model using a Scikit-learn Pipeline.

Inference: A Streamlit web app that loads the pre-trained model to provide real-time predictions.

🛠 Tech Stack:
Core: Python, Pandas, NumPy

Machine Learning: Scikit-learn (SVC, StandardScaler, Pipeline)

Deployment: Streamlit, Joblib

📊 Model Features:
The prediction is based on key financial indicators:

Applicant & Co-applicant Income

Loan Amount & Term

Credit History & Marital Status

How to Run:
Install dependencies: pip install 

Train the model: python Loan_Model_SVC.py

Launch the app: streamlit run Loan_Approval_Checker.py
