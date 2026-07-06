"""
preprocess.py
-------------
Smart Lender -- Data Preprocessing Pipeline

Steps:
1. Load raw dataset from dataset/loan_prediction.csv
2. Drop Loan_ID (identifier column)
3. Handle missing values (mean/median for numeric, mode for categorical)
4. Label encode categorical columns
5. Split features and target
6. Apply SMOTE to balance classes
7. Scale features with StandardScaler
8. Train/test split (80/20, random_state=42)
9. Save scaler as scaler.pkl
10. Return preprocessed arrays for model training
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ─── Constants ────────────────────────────────────────────────────────────────
DATASET_PATH  = "dataset/loan_prediction.csv"
SCALER_PATH   = "scaler.pkl"
RANDOM_STATE  = 42

CATEGORICAL_COLS = [
    "Gender", "Married", "Dependents",
    "Education", "Self_Employed", "Property_Area"
]
NUMERICAL_COLS = [
    "ApplicantIncome", "CoapplicantIncome",
    "LoanAmount", "Loan_Amount_Term", "Credit_History"
]
TARGET_COL = "Loan_Status"


# ─── Functions ────────────────────────────────────────────────────────────────

def load_data(path: str = DATASET_PATH) -> pd.DataFrame:
    """Load the loan prediction CSV dataset."""
    df = pd.read_csv(path)
    print(f"✅ Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values:
    - Categorical → mode
    - Numerical   → median
    """
    df = df.copy()

    for col in CATEGORICAL_COLS:
        if col in df.columns and df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"  [impute] {col} → mode = '{mode_val}'")

    for col in NUMERICAL_COLS:
        if col in df.columns and df[col].isnull().any():
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"  [impute] {col} → median = {median_val:.2f}")

    print(f"✅ Missing values handled. Remaining nulls: {df.isnull().sum().sum()}")
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode all categorical columns including the target."""
    df = df.copy()
    le = LabelEncoder()

    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))

    # Encode target: Y→1, N→0
    df[TARGET_COL] = df[TARGET_COL].map({"Y": 1, "N": 0})
    print("✅ Categorical columns encoded")
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return ordered feature column list (same order used during prediction)."""
    drop_cols = ["Loan_ID", TARGET_COL]
    return [c for c in df.columns if c not in drop_cols]


def preprocess(path: str = DATASET_PATH):
    """
    Full preprocessing pipeline.

    Returns:
        X_train, X_test, y_train, y_test (all numpy arrays)
        feature_names (list of str)
    """
    # 1. Load
    df = load_data(path)

    # 2. Drop identifier
    if "Loan_ID" in df.columns:
        df.drop(columns=["Loan_ID"], inplace=True)

    # 3. Handle missing values
    df = handle_missing_values(df)

    # 4. Encode
    df = encode_categoricals(df)

    # 5. Split X / y
    feature_names = get_feature_columns(df)
    X = df[feature_names].values
    y = df[TARGET_COL].values

    print(f"\n📊 Class distribution before SMOTE:")
    unique, counts = np.unique(y, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"   Class {u}: {c} samples")

    # 6. SMOTE (balance)
    smote = SMOTE(random_state=RANDOM_STATE)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    print(f"\n📊 Class distribution after SMOTE:")
    unique, counts = np.unique(y_resampled, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"   Class {u}: {c} samples")

    # 7. Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_resampled, y_resampled,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_resampled,
    )

    # 8. Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # 9. Save scaler
    joblib.dump(scaler, SCALER_PATH)
    print(f"\n✅ Scaler saved → {SCALER_PATH}")

    # Save feature names for reference
    joblib.dump(feature_names, "models/feature_names.pkl")

    print(f"\n✅ Preprocessing complete")
    print(f"   X_train: {X_train.shape}  |  X_test: {X_test.shape}")
    print(f"   y_train: {y_train.shape}  |  y_test: {y_test.shape}")
    print(f"\n🔑 Feature order: {feature_names}")

    return X_train, X_test, y_train, y_test, feature_names


if __name__ == "__main__":
    preprocess()
