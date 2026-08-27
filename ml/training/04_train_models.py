"""
Trains Random Forest and XGBoost on the engineered German Credit feature set.
"""
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = str(PROJECT_ROOT / "data" / "processed" / "german_credit_features.csv")
MODEL_DIR = str(PROJECT_ROOT / "ml" / "models")

DROP_COLS = [
    "target", "target_binary", "sex", "sex_flag_for_audit_only",
    "saving_accounts", "checking_account",
]


def load_xy():
    df = pd.read_csv(DATA_PATH)
    audit_sex = df["sex_flag_for_audit_only"].copy()
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    y = df["target_binary"]
    return X, y, audit_sex


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    print(f"\n{name}: Acc={accuracy_score(y_test, preds):.3f} "
          f"Prec={precision_score(y_test, preds):.3f} Recall={recall_score(y_test, preds):.3f} "
          f"F1={f1_score(y_test, preds):.3f} AUC={roc_auc_score(y_test, proba):.3f}")


def main():
    X, y, audit_sex = load_xy()
    X_train, X_test, y_train, y_test, sex_train, sex_test = train_test_split(
        X, y, audit_sex, test_size=0.2, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5,
                                 class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    evaluate("Random Forest", rf, X_test, y_test)
    joblib.dump(rf, f"{MODEL_DIR}/random_forest.pkl")

    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()
    xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                         scale_pos_weight=neg / pos, random_state=42, eval_metric="logloss")
    xgb.fit(X_train, y_train)
    evaluate("XGBoost", xgb, X_test, y_test)
    joblib.dump(xgb, f"{MODEL_DIR}/xgboost.pkl")

    joblib.dump(list(X.columns), f"{MODEL_DIR}/feature_columns.pkl")
    print(f"\nModels saved to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
