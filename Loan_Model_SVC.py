import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("Loan_train.csv")

print(df.head())
print()
print(df.info())

features = [
    'ApplicantIncome',
    'CoapplicantIncome',
    'LoanAmount',
    'Loan_Amount_Term',
    'Credit_History',
    'Married',
    'Education'
]

status = "Loan_Status"

'''Creating df, and clear the empty lines if exists from our data.'''
data = df[features + [status]]
data = data.dropna()

'''Mapping words to numbers with 'map' func.'''

data['Married'] = data['Married'].map({'Yes': 1, 'No': 0})
data['Education'] = data['Education'].map({'Graduate': 1, 'Not Graduate': 0})
data['Loan_Status'] = data['Loan_Status'].map({'Y': 1, 'N': 0})


X = data[features]
y = data[status]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

''' 
1.Scale all data to same form.
2.choosing SVC model to work with and add probability of success 
'''
pipeline = Pipeline([ ("scaler", StandardScaler()), ("model", SVC(kernel="rbf", probability=True)) ])

'''Fitting and save the model'''
pipeline.fit(X, y)
joblib.dump(pipeline, 'loan_model.joblib')
print("The model is trained and saved successfully.")

