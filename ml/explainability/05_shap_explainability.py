"""
Adds Explainable AI to the XGBoost model via SHAP.
"""
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = str(PROJECT_ROOT / "data" / "processed" / "german_credit_features.csv")
MODEL_DIR = str(PROJECT_ROOT / "ml" / "models")
REPORTS_DIR = str(PROJECT_ROOT / "reports")

DROP_COLS = [
    "target", "target_binary", "sex", "sex_flag_for_audit_only",
    "saving_accounts", "checking_account",
]


def load_data_and_model():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    y = df["target_binary"]
    model = joblib.load(f"{MODEL_DIR}/xgboost.pkl")
    return X, y, model


def main():
    X, y, model = load_data_and_model()
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    plt.figure()
    shap.summary_plot(shap_values, X, show=False, max_display=12)
    plt.tight_layout()
    plt.savefig(f"{REPORTS_DIR}/07_shap_summary.png", dpi=130, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {REPORTS_DIR}/07_shap_summary.png")

    joblib.dump(explainer, f"{MODEL_DIR}/shap_explainer.pkl")
    print(f"Saved SHAP explainer -> {MODEL_DIR}/shap_explainer.pkl")


if __name__ == "__main__":
    main()
