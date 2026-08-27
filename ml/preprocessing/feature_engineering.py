"""
Feature engineering: encoding, ratio features, log-transform, age bucketing.
"""
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAVINGS_ORDER = {"none": 0, "little": 1, "moderate": 2, "quite rich": 3, "rich": 4}
CHECKING_ORDER = {"none": 0, "little": 1, "moderate": 2, "rich": 3}


def age_bucket(age):
    if age < 25:
        return "young_under25"
    elif age < 40:
        return "adult_25to39"
    elif age < 55:
        return "mid_40to54"
    else:
        return "senior_55plus"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["saving_accounts_ord"] = df["saving_accounts"].map(SAVINGS_ORDER)
    df["checking_account_ord"] = df["checking_account"].map(CHECKING_ORDER)
    df = pd.get_dummies(df, columns=["housing", "purpose", "job"], prefix=["housing", "purpose", "job"])
    df["sex_flag_for_audit_only"] = df["sex"]
    df["monthly_burden"] = df["credit_amount"] / df["duration_months"]
    df["amount_per_age"] = df["credit_amount"] / df["age"]
    df["is_long_duration"] = (df["duration_months"] > 24).astype(int)
    df["log_credit_amount"] = np.log1p(df["credit_amount"])
    df["age_group"] = df["age"].apply(age_bucket)
    df = pd.get_dummies(df, columns=["age_group"], prefix="age_group")
    df.columns = (
        df.columns.str.replace(r"[\s/]+", "_", regex=True)
                  .str.replace(r"[<>\[\]]", "", regex=True)
    )
    df["target_binary"] = (df["target"] == "bad").astype(int)
    return df


if __name__ == "__main__":
    df = pd.read_csv(str(PROJECT_ROOT / "data" / "processed" / "german_credit_kaggle_clean.csv"))
    fe_df = engineer_features(df)
    out_path = str(PROJECT_ROOT / "data" / "processed" / "german_credit_features.csv")
    fe_df.to_csv(out_path, index=False)
    print(f"Saved -> {out_path}")
    print("Shape:", fe_df.shape)
