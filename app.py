"""
app.py
------
Smart Lender – Flask Web Application Controller

Routes:
  GET  /           → Render loan application form (index.html)
  POST /predict    → Process form, run prediction, render result (result.html)
  GET  /health     → Health check endpoint for deployment

On startup:
  - Loads xgboost_model.pkl
  - Loads scaler.pkl
  - Loads feature_names.pkl (preserves training feature order)
"""

import os
import traceback

import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

# ─── App Init ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "smartlender-secret-2024")

# ─── Load Artifacts ───────────────────────────────────────────────────────────
MODEL_PATH        = "xgboost_model.pkl"
SCALER_PATH       = "scaler.pkl"
FEATURE_NAMES_PATH = "models/feature_names.pkl"

try:
    model         = joblib.load(MODEL_PATH)
    scaler        = joblib.load(SCALER_PATH)
    feature_names = joblib.load(FEATURE_NAMES_PATH)
    print(f"✅ Model loaded    → {MODEL_PATH}")
    print(f"✅ Scaler loaded   → {SCALER_PATH}")
    print(f"✅ Features loaded → {feature_names}")
except FileNotFoundError as e:
    print(f"⚠️  Artifact not found: {e}")
    print("   Run: python generate_dataset.py && python train_models.py")
    model = scaler = feature_names = None


# ─── Encoding Maps (must match preprocess.py label encoding) ──────────────────
ENCODINGS = {
    "Gender"       : {"Male": 1, "Female": 0},
    "Married"      : {"Yes": 1, "No": 0},
    "Dependents"   : {"0": 0, "1": 1, "2": 2, "3+": 3},
    "Education"    : {"Graduate": 0, "Not Graduate": 1},
    "Self_Employed": {"Yes": 1, "No": 0},
    "Property_Area": {"Rural": 0, "Semiurban": 1, "Urban": 2},
}

# Ordered feature list used during training
FEATURE_ORDER = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
    "Loan_Amount_Term", "Credit_History", "Property_Area",
]


def encode_input(form_data: dict) -> np.ndarray:
    """
    Parse and encode HTML form data into a numpy array
    in the exact feature order used during training.

    Args:
        form_data: dict-like object from request.form

    Returns:
        np.ndarray of shape (1, n_features)
    """
    features = []

    for col in FEATURE_ORDER:
        raw = form_data.get(col, "")
        if col in ENCODINGS:
            val = ENCODINGS[col].get(raw, 0)
        else:
            # Numerical – cast to float, default 0
            try:
                val = float(raw) if raw != "" else 0.0
            except ValueError:
                val = 0.0
        features.append(val)

    return np.array(features, dtype=float).reshape(1, -1)


def get_confidence(probability: float) -> tuple:
    """
    Convert raw probability into a human-readable confidence band.

    Returns:
        (confidence_pct: float, band: str, color: str)
    """
    pct = round(probability * 100, 1)
    if pct >= 80:
        return pct, "Very High", "#2ecc71"
    elif pct >= 65:
        return pct, "High", "#27ae60"
    elif pct >= 50:
        return pct, "Moderate", "#f39c12"
    else:
        return pct, "Low", "#e74c3c"


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Render the main loan application form."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Handle form submission:
    1. Parse & encode form inputs
    2. Scale with saved StandardScaler
    3. Predict with XGBoost model
    4. Calculate confidence score
    5. Render result page
    """
    if model is None or scaler is None:
        return render_template(
            "result.html",
            error="Model not loaded. Please train the model first.",
        ), 503

    try:
        # 1. Encode form data
        X = encode_input(request.form)

        # 2. Scale
        X_scaled = scaler.transform(X)

        # 3. Predict
        prediction = model.predict(X_scaled)[0]
        proba      = model.predict_proba(X_scaled)[0]

        approved          = int(prediction) == 1
        approval_prob     = proba[1]  # probability of approval
        rejection_prob    = proba[0]  # probability of rejection
        display_prob      = approval_prob if approved else rejection_prob

        confidence, band, conf_color = get_confidence(display_prob)

        # 4. Collect applicant summary for result page
        applicant_data = {
            "Gender"             : request.form.get("Gender", "N/A"),
            "Marital Status"     : request.form.get("Married", "N/A"),
            "Dependents"         : request.form.get("Dependents", "N/A"),
            "Education"          : request.form.get("Education", "N/A"),
            "Self Employed"      : request.form.get("Self_Employed", "N/A"),
            "Applicant Income"   : f"₹{float(request.form.get('ApplicantIncome', 0)):,.0f}",
            "Co-applicant Income": f"₹{float(request.form.get('CoapplicantIncome', 0)):,.0f}",
            "Loan Amount"        : f"₹{float(request.form.get('LoanAmount', 0)):,.0f}K",
            "Loan Term"          : f"{request.form.get('Loan_Amount_Term', 'N/A')} months",
            "Credit History"     : "Good (1)" if request.form.get("Credit_History") == "1" else "Poor (0)",
            "Property Area"      : request.form.get("Property_Area", "N/A"),
        }

        return render_template(
            "result.html",
            approved       = approved,
            confidence     = confidence,
            conf_band      = band,
            conf_color     = conf_color,
            approval_prob  = round(approval_prob  * 100, 1),
            rejection_prob = round(rejection_prob * 100, 1),
            applicant      = applicant_data,
            error          = None,
        )

    except Exception as exc:
        print(traceback.format_exc())
        return render_template(
            "result.html",
            error=f"Prediction error: {str(exc)}",
        ), 500


@app.route("/health")
def health():
    """Health check endpoint for IBM Cloud / load balancers."""
    return jsonify({
        "status" : "ok",
        "model"  : "loaded" if model else "not_loaded",
        "scaler" : "loaded" if scaler else "not_loaded",
    })


# ─── Entry Point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
