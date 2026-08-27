"""
Inference module — the single source of truth for turning a RAW customer
application into a risk prediction + SHAP-based reason list.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from ml.preprocessing.feature_engineering import engineer_features  # noqa: E402

MODEL_DIR = str(PROJECT_ROOT / "ml" / "models")

_model = joblib.load(f"{MODEL_DIR}/xgboost.pkl")
_explainer = joblib.load(f"{MODEL_DIR}/shap_explainer.pkl")
_feature_columns = joblib.load(f"{MODEL_DIR}/feature_columns.pkl")

DROP_COLS = [
    "target", "target_binary", "sex", "sex_flag_for_audit_only",
    "saving_accounts", "checking_account",
]


def _build_feature_row(customer: dict) -> pd.DataFrame:
    raw_df = pd.DataFrame([{
        "age": customer["age"], "sex": customer["sex"], "job": customer["job"],
        "housing": customer["housing"], "saving_accounts": customer["saving_accounts"],
        "checking_account": customer["checking_account"], "credit_amount": customer["credit_amount"],
        "duration_months": customer["duration_months"], "purpose": customer["purpose"],
        "target": "good",
    }])
    fe_df = engineer_features(raw_df)
    fe_df = fe_df.drop(columns=[c for c in DROP_COLS if c in fe_df.columns] + ["target_binary"])
    fe_df = fe_df.reindex(columns=_feature_columns, fill_value=0)
    return fe_df


def explain_prediction(shap_values_row, feature_names, X_row, top_n=5):
    contributions = pd.Series(shap_values_row, index=feature_names)
    contributions = contributions.reindex(contributions.abs().sort_values(ascending=False).index)
    reasons = []
    for feat, val in contributions.head(top_n).items():
        direction = "increases risk" if val > 0 else "decreases risk"
        raw_value = X_row[feat]
        if isinstance(raw_value, (np.integer,)):
            clean_value = int(raw_value)
        elif isinstance(raw_value, (np.floating,)):
            clean_value = round(float(raw_value), 3)
        elif isinstance(raw_value, (np.bool_, bool)):
            clean_value = bool(raw_value)
        else:
            clean_value = raw_value
        reasons.append({"feature": feat, "value": clean_value, "impact": round(float(val), 4), "direction": direction})
    return reasons


def predict_customer(customer: dict) -> dict:
    X_row = _build_feature_row(customer)
    proba_bad = float(_model.predict_proba(X_row)[0, 1])
    prediction = "bad" if proba_bad >= 0.5 else "good"
    shap_values = _explainer.shap_values(X_row)
    reasons = explain_prediction(shap_values[0], X_row.columns, X_row.iloc[0])
    return {
        "prediction": prediction, "risk_probability": round(proba_bad, 4),
        "decision": "Reject" if prediction == "bad" else "Approve", "top_reasons": reasons,
    }
