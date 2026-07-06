"""
train_models.py
---------------
Smart Lender -- Model Training & Evaluation Pipeline

Trains 4 classifiers:
  1. Decision Tree
  2. Random Forest
  3. K-Nearest Neighbors
  4. XGBoost

Evaluates each model and prints a comparison table.
Auto-saves the best model as xgboost_model.pkl (XGBoost is our champion).
Also saves all confusion matrix plots to outputs/.
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")          # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from preprocess import preprocess

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
MODEL_PATH   = "xgboost_model.pkl"
OUTPUTS_DIR  = "outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def evaluate_model(name: str, model, X_train, X_test, y_train, y_test) -> dict:
    """Train, predict, and return evaluation metrics for one model."""
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test  = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc  = accuracy_score(y_test,  y_pred_test)
    precision = precision_score(y_test, y_pred_test, zero_division=0)
    recall    = recall_score(y_test,    y_pred_test, zero_division=0)
    f1        = f1_score(y_test,        y_pred_test, zero_division=0)

    print(f"\n{'─'*50}")
    print(f"  Model : {name}")
    print(f"{'─'*50}")
    print(f"  Train Accuracy : {train_acc:.4f}  ({train_acc*100:.2f}%)")
    print(f"  Test  Accuracy : {test_acc:.4f}  ({test_acc*100:.2f}%)")
    print(f"  Precision      : {precision:.4f}")
    print(f"  Recall         : {recall:.4f}")
    print(f"  F1 Score       : {f1:.4f}")
    print(f"\n  Classification Report:\n")
    print(classification_report(y_test, y_pred_test,
                                target_names=["Rejected", "Approved"]))

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred_test)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Rejected", "Approved"],
                yticklabels=["Rejected", "Approved"], ax=ax)
    ax.set_title(f"Confusion Matrix – {name}", fontsize=13, fontweight="bold")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    safe_name = name.lower().replace(" ", "_")
    plt.savefig(f"{OUTPUTS_DIR}/cm_{safe_name}.png", dpi=120)
    plt.close()

    return {
        "Model"          : name,
        "Train Accuracy" : round(train_acc * 100, 2),
        "Test Accuracy"  : round(test_acc  * 100, 2),
        "Precision"      : round(precision  * 100, 2),
        "Recall"         : round(recall     * 100, 2),
        "F1 Score"       : round(f1         * 100, 2),
    }


def plot_comparison(results: list):
    """Bar chart comparing all models on Test Accuracy."""
    df = pd.DataFrame(results)
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#4f83cc", "#2db37a", "#f5a623", "#e74c3c"]
    bars = ax.bar(df["Model"], df["Test Accuracy"], color=colors, width=0.5)
    ax.bar_label(bars, fmt="%.2f%%", fontsize=11, fontweight="bold", padding=3)
    ax.set_ylim(60, 100)
    ax.set_title("Model Comparison – Test Accuracy (%)",
                 fontsize=14, fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xlabel("Model")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"{OUTPUTS_DIR}/model_comparison.png", dpi=120)
    plt.close()
    print(f"\n✅ Comparison chart saved → {OUTPUTS_DIR}/model_comparison.png")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  SMART LENDER – Model Training Pipeline")
    print("=" * 60)

    # Preprocessing
    X_train, X_test, y_train, y_test, feature_names = preprocess()

    # ── Define models ──────────────────────────────────────────────────────────
    models = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_split=10,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=7,
            weights="distance",
            metric="euclidean",
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        ),
    }

    # ── Train & evaluate ───────────────────────────────────────────────────────
    results = []
    trained_models = {}

    for name, model in models.items():
        metrics = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        results.append(metrics)
        trained_models[name] = model

    # ── Comparison table ───────────────────────────────────────────────────────
    df_results = pd.DataFrame(results)
    print("\n" + "=" * 60)
    print("  MODEL COMPARISON TABLE")
    print("=" * 60)
    print(df_results.to_string(index=False))
    df_results.to_csv(f"{OUTPUTS_DIR}/model_comparison.csv", index=False)

    # ── Best model (XGBoost by design; verify by F1) ───────────────────────────
    best_idx  = df_results["F1 Score"].idxmax()
    best_name = df_results.loc[best_idx, "Model"]
    best_model = trained_models[best_name]

    print(f"\n🏆 Best Model: {best_name}")
    print(f"   Test Accuracy : {df_results.loc[best_idx, 'Test Accuracy']}%")
    print(f"   F1 Score      : {df_results.loc[best_idx, 'F1 Score']}%")

    # ── Save best model ────────────────────────────────────────────────────────
    joblib.dump(best_model, MODEL_PATH)
    print(f"\n✅ Best model saved → {MODEL_PATH}")

    # Also save XGBoost explicitly (required by app.py)
    joblib.dump(trained_models["XGBoost"], "xgboost_model.pkl")

    # ── Bar chart ──────────────────────────────────────────────────────────────
    plot_comparison(results)

    print("\n" + "=" * 60)
    print("  Training Complete! All artifacts saved.")
    print("=" * 60)


if __name__ == "__main__":
    main()
