"""
Preprocessing for the Kaggle "German Credit Data with Risk" dataset (kabure),
mirrored from: https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk
"""
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

JOB_MAP = {
    0: "unemployed/unskilled non-resident",
    1: "unskilled resident",
    2: "skilled",
    3: "highly skilled",
}


def load_and_clean(raw_path: str) -> pd.DataFrame:
    df = pd.read_csv(raw_path, index_col=0)
    df["Saving accounts"] = df["Saving accounts"].fillna("none")
    df["Checking account"] = df["Checking account"].fillna("none")
    df["Job"] = df["Job"].map(JOB_MAP)
    df = df.rename(columns={
        "Age": "age", "Sex": "sex", "Job": "job", "Housing": "housing",
        "Saving accounts": "saving_accounts", "Checking account": "checking_account",
        "Credit amount": "credit_amount", "Duration": "duration_months",
        "Purpose": "purpose", "Risk": "target",
    })
    return df


if __name__ == "__main__":
    df = load_and_clean(str(PROJECT_ROOT / "data" / "raw" / "german_credit_kaggle.csv"))
    out_path = str(PROJECT_ROOT / "data" / "processed" / "german_credit_kaggle_clean.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved -> {out_path}")
    print(df.shape)
    print(df.isnull().sum().sum(), "nulls remaining")
