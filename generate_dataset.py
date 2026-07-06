"""
generate_dataset.py
-------------------
Generates a synthetic Kaggle-compatible Loan Prediction Dataset (614 rows)
and saves it to dataset/loan_prediction.csv.

Run once before preprocess.py and train_models.py.
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd

np.random.seed(42)
N = 614

loan_ids = [f"LP{str(i).zfill(6)}" for i in range(1, N + 1)]

gender        = np.random.choice(["Male", "Female"], N, p=[0.80, 0.20])
married       = np.random.choice(["Yes", "No"], N, p=[0.65, 0.35])
dependents    = np.random.choice(["0", "1", "2", "3+"], N, p=[0.57, 0.17, 0.16, 0.10])
education     = np.random.choice(["Graduate", "Not Graduate"], N, p=[0.78, 0.22])
self_employed = np.random.choice(["Yes", "No"], N, p=[0.14, 0.86])

# Income correlated with education
applicant_income = np.where(
    education == "Graduate",
    np.random.lognormal(mean=8.3, sigma=0.6, size=N).astype(int),
    np.random.lognormal(mean=7.8, sigma=0.5, size=N).astype(int),
)
applicant_income = np.clip(applicant_income, 1000, 81000)

coapplicant_income = np.random.choice(
    [0], N, p=[1.0]
)  # many co-applicants have 0 income
mask = np.random.random(N) > 0.38
coapplicant_income = np.where(
    mask,
    np.random.lognormal(mean=7.2, sigma=0.7, size=N).astype(int),
    0,
)

loan_amount = (
    (applicant_income + coapplicant_income) * np.random.uniform(0.3, 1.5, N) / 1000
).astype(int)
loan_amount = np.clip(loan_amount, 9, 700)

loan_amount_term = np.random.choice([12, 36, 60, 84, 120, 180, 240, 300, 360, 480], N,
                                     p=[0.01, 0.01, 0.01, 0.02, 0.03, 0.05, 0.05, 0.04, 0.75, 0.03])

credit_history = np.random.choice([1.0, 0.0], N, p=[0.84, 0.16])

property_area = np.random.choice(["Urban", "Semiurban", "Rural"], N, p=[0.38, 0.37, 0.25])

# Loan status logic (realistic approval rules)
approval_prob = np.where(
    (credit_history == 1.0) & (applicant_income > 3000),
    0.80,
    np.where(
        (credit_history == 1.0),
        0.65,
        np.where(
            (applicant_income > 5000),
            0.35,
            0.15,
        ),
    ),
)
loan_status = np.where(np.random.random(N) < approval_prob, "Y", "N")

# Inject ~8% missing values naturally
def inject_missing(arr, rate=0.05):
    arr = arr.astype(object)
    idx = np.random.choice(len(arr), int(len(arr) * rate), replace=False)
    arr[idx] = np.nan
    return arr

gender_col         = inject_missing(gender, 0.02)
married_col        = inject_missing(married, 0.01)
dependents_col     = inject_missing(dependents, 0.02)
self_employed_col  = inject_missing(self_employed, 0.03)
loan_amount_col    = inject_missing(loan_amount.astype(object), 0.04)
term_col           = inject_missing(loan_amount_term.astype(object), 0.02)
credit_col         = inject_missing(credit_history.astype(object), 0.08)

df = pd.DataFrame({
    "Loan_ID"            : loan_ids,
    "Gender"             : gender_col,
    "Married"            : married_col,
    "Dependents"         : dependents_col,
    "Education"          : education,
    "Self_Employed"      : self_employed_col,
    "ApplicantIncome"    : applicant_income,
    "CoapplicantIncome"  : coapplicant_income.astype(float),
    "LoanAmount"         : loan_amount_col,
    "Loan_Amount_Term"   : term_col,
    "Credit_History"     : credit_col,
    "Property_Area"      : property_area,
    "Loan_Status"        : loan_status,
})

df.to_csv("dataset/loan_prediction.csv", index=False)
print(f"✅ Dataset saved → dataset/loan_prediction.csv  ({N} rows)")
print(df["Loan_Status"].value_counts())
