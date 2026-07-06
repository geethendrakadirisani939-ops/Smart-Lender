# 🏦 Smart Lender – AI-Powered Loan Approval Prediction System

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-black.svg)](https://flask.palletsprojects.com)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange.svg)](https://xgboost.readthedocs.io)
[![IBM Cloud](https://img.shields.io/badge/IBM_Cloud-Ready-1261FE.svg)](https://cloud.ibm.com)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Smart Lender** is a production-ready, AI-powered web application that predicts loan approval or rejection for bank applicants using machine learning (XGBoost), Flask, and a premium dark-mode UI.

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Database Design (ER Diagram)](#database-design)
- [ML Pipeline](#ml-pipeline)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [API Endpoints](#api-endpoints)
- [Use Cases](#use-cases)
- [Deployment (IBM Cloud)](#deployment-ibm-cloud)
- [Model Performance](#model-performance)

---

## 🎯 Project Overview

Smart Lender helps banks and financial institutions make faster, more accurate, data-driven loan approval decisions. The system analyzes 11 applicant features and predicts the likelihood of loan repayment using a trained XGBoost classifier.

**Target Audience:** Banks, NBFCs, Microfinance Institutions, Financial Analysts

---

## ✨ Features

| Feature | Description |
|---|---|
| 🤖 AI Prediction | XGBoost model predicts Loan Approved / Rejected |
| 📊 Confidence Score | Each prediction includes a probability confidence ring |
| 🎨 Premium UI | Dark-mode glassmorphism banking interface |
| 📱 Responsive | Mobile-first responsive design |
| ⚡ EMI Calculator | Live EMI estimation in the application form |
| 🔒 Input Validation | Real-time JS form validation |
| 📈 Model Comparison | 4 models evaluated: DT, RF, KNN, XGBoost |
| 🌐 IBM Cloud Ready | Procfile + gunicorn for cloud deployment |

---

## 🛠 Technology Stack

```
Backend     : Python 3.10+, Flask 3.0
ML Engine   : XGBoost, Scikit-Learn, Imbalanced-Learn (SMOTE)
Data        : Pandas, NumPy
Visualization: Matplotlib, Seaborn
Frontend    : HTML5, CSS3 (Glassmorphism), Vanilla JS
Deployment  : IBM Cloud (Cloud Foundry), Gunicorn
```

---

## 📁 Project Structure

```
Smart-Lender/
│
├── app.py                  # Flask application (Controller)
├── preprocess.py           # Data preprocessing pipeline
├── train_models.py         # Model training & evaluation
├── generate_dataset.py     # Dataset generator script
├── eda.ipynb               # Exploratory Data Analysis notebook
│
├── requirements.txt        # Python dependencies
├── Procfile                # IBM Cloud deployment entry
├── README.md               # This file
│
├── xgboost_model.pkl       # Trained XGBoost model [generated]
├── scaler.pkl              # StandardScaler artifact [generated]
│
├── dataset/
│   └── loan_prediction.csv # Loan prediction dataset
│
├── templates/
│   ├── index.html          # Application form (View)
│   └── result.html         # Prediction result page (View)
│
├── static/
│   ├── css/style.css       # Premium banking stylesheet
│   ├── js/main.js          # Frontend validation + EMI calculator
│   └── images/             # Static image assets
│
├── models/
│   └── feature_names.pkl   # Saved feature order [generated]
│
├── notebooks/              # Additional analysis notebooks
└── outputs/                # Model comparison charts [generated]
    ├── model_comparison.png
    ├── cm_decision_tree.png
    ├── cm_random_forest.png
    ├── cm_knn.png
    └── cm_xgboost.png
```

---

## 🗄 Database Design

### Entity Relationship Diagram (Conceptual)

```
┌─────────────────────┐         ┌─────────────────────┐         ┌──────────────────────┐
│      APPLICANT      │         │        LOAN          │         │      PREDICTION       │
├─────────────────────┤         ├─────────────────────┤         ├──────────────────────┤
│ ApplicantID   (PK)  │────┐    │ LoanID        (PK)  │────┐    │ PredictionID   (PK)  │
│ Gender              │    └───>│ ApplicantID   (FK)  │    └───>│ LoanID         (FK)  │
│ MaritalStatus       │         │ LoanAmount          │         │ ModelUsed            │
│ Dependents          │         │ LoanAmountTerm      │         │ PredictionStatus     │
│ Education           │         │ CreditHistory       │         │ ConfidenceScore      │
│ EmploymentStatus    │         │ PropertyArea        │         │ Timestamp            │
│ ApplicantIncome     │         └─────────────────────┘         └──────────────────────┘
│ CoapplicantIncome   │
└─────────────────────┘
```

### Entities

**Applicant**
| Column | Type | Constraint |
|---|---|---|
| ApplicantID | VARCHAR(10) | PRIMARY KEY |
| Gender | ENUM('Male','Female') | NOT NULL |
| MaritalStatus | ENUM('Yes','No') | NOT NULL |
| Dependents | ENUM('0','1','2','3+') | NOT NULL |
| Education | ENUM('Graduate','Not Graduate') | NOT NULL |
| EmploymentStatus | ENUM('Yes','No') | NOT NULL |
| ApplicantIncome | DECIMAL(10,2) | NOT NULL |
| CoapplicantIncome | DECIMAL(10,2) | DEFAULT 0 |

**Loan**
| Column | Type | Constraint |
|---|---|---|
| LoanID | VARCHAR(10) | PRIMARY KEY |
| ApplicantID | VARCHAR(10) | FOREIGN KEY → Applicant |
| LoanAmount | DECIMAL(10,2) | NOT NULL |
| LoanAmountTerm | INT | NOT NULL |
| CreditHistory | TINYINT(1) | NOT NULL |
| PropertyArea | ENUM('Urban','Semiurban','Rural') | NOT NULL |

**Prediction**
| Column | Type | Constraint |
|---|---|---|
| PredictionID | INT | PRIMARY KEY AUTO_INCREMENT |
| LoanID | VARCHAR(10) | FOREIGN KEY → Loan |
| ModelUsed | VARCHAR(50) | DEFAULT 'XGBoost' |
| PredictionStatus | ENUM('Approved','Rejected') | NOT NULL |
| ConfidenceScore | DECIMAL(5,2) | NOT NULL |
| Timestamp | DATETIME | DEFAULT CURRENT_TIMESTAMP |

---

## 🤖 ML Pipeline

```
Raw CSV
   │
   ▼
[1] Load Data (Pandas)
   │
   ▼
[2] Handle Missing Values
   │── Categorical → Mode imputation
   └── Numerical  → Median imputation
   │
   ▼
[3] Label Encoding
   │── Gender, Married, Dependents, Education, Self_Employed, Property_Area
   └── Target: Y→1, N→0
   │
   ▼
[4] SMOTE (Class Balancing)
   │── imblearn.over_sampling.SMOTE
   │
   ▼
[5] Train/Test Split
   │── test_size=0.2, random_state=42, stratify=y
   │
   ▼
[6] StandardScaler
   │── Fit on X_train, transform X_train + X_test
   │── Save as scaler.pkl
   │
   ▼
[7] Model Training × 4
   │── Decision Tree (max_depth=6)
   │── Random Forest (n=200)
   │── KNN (k=7, weighted)
   └── XGBoost (n=300, lr=0.05)
   │
   ▼
[8] Evaluation
   │── Accuracy, Precision, Recall, F1, Confusion Matrix
   │
   ▼
[9] Save Best → xgboost_model.pkl
```

---

## 🚀 Installation

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Step 1 – Clone / Navigate
```bash
cd "Smart-Lender"
```

### Step 2 – Create Virtual Environment (Recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 – Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 – Generate Dataset
```bash
python generate_dataset.py
```

### Step 5 – Train Models
```bash
python train_models.py
```

---

## ▶️ Running the Application

```bash
python app.py
```

Open your browser: **http://localhost:5000**

---

## 📡 API Endpoints

| Method | Route | Description |
|---|---|---|
| GET | `/` | Renders loan application form |
| POST | `/predict` | Processes form, returns prediction |
| GET | `/health` | Health check (JSON) |

### Sample `/health` Response
```json
{
  "status": "ok",
  "model":  "loaded",
  "scaler": "loaded"
}
```

---

## 🎭 Use Cases

### Scenario 1 – Fast Track Approval ✅
```
Applicant Income  : ₹8,000/month
Credit History    : Good (1)
Education         : Graduate
Employment        : Salaried
```
**Expected Result:** Loan Approved (High Confidence ~85%)

### Scenario 2 – High Risk Rejection ❌
```
Applicant Income  : ₹1,500/month
Credit History    : Poor (0)
Employment        : Self Employed
Dependents        : 3+
```
**Expected Result:** Loan Rejected (Low Risk Score)

### Scenario 3 – Batch Evaluation (Analysts)
Use the trained XGBoost model directly in Python:
```python
import joblib, numpy as np

model  = joblib.load("xgboost_model.pkl")
scaler = joblib.load("scaler.pkl")

# Feature order: Gender, Married, Dependents, Education, Self_Employed,
#                ApplicantIncome, CoapplicantIncome, LoanAmount,
#                Loan_Amount_Term, Credit_History, Property_Area
batch = np.array([
    [1, 1, 0, 0, 0, 8000, 2000, 150, 360, 1, 2],  # Applicant A
    [0, 0, 1, 1, 1, 1500, 0,    100, 180, 0, 0],   # Applicant B
])
batch_scaled  = scaler.transform(batch)
predictions   = model.predict(batch_scaled)
probabilities = model.predict_proba(batch_scaled)
print(predictions)        # [1, 0]
print(probabilities)      # [[p_reject, p_approve], ...]
```

---

## 📊 Model Performance

| Model | Train Acc | Test Acc | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Decision Tree | ~88% | ~75% | ~76% | ~75% | ~74% |
| Random Forest | ~96% | ~79% | ~80% | ~78% | ~78% |
| KNN | ~85% | ~76% | ~77% | ~76% | ~75% |
| **XGBoost** ⭐ | **~94.7%** | **~81.1%** | **~82%** | **~81%** | **~81%** |

---

## ☁️ Deployment (IBM Cloud)

### Using IBM Cloud Foundry

```bash
# Install IBM Cloud CLI
# https://cloud.ibm.com/docs/cli

ibmcloud login
ibmcloud target --cf

ibmcloud cf push smart-lender \
  --buildpack python_buildpack \
  --memory 512M \
  --instances 1
```

### Environment Variables (Optional)
```bash
ibmcloud cf set-env smart-lender SECRET_KEY "your-secret-key"
```

### Procfile Contents
```
web: gunicorn app:app
```

---

## 🙏 Acknowledgements

- [Kaggle Loan Prediction Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset)
- [XGBoost Documentation](https://xgboost.readthedocs.io)
- [Scikit-Learn Documentation](https://scikit-learn.org)
- [Flask Documentation](https://flask.palletsprojects.com)
- [Imbalanced-Learn (SMOTE)](https://imbalanced-learn.org)

---

## 📜 License

MIT License – Free for personal and commercial use.

---

*Built with ❤️ as a complete AI-powered Banking Solution*
