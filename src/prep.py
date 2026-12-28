"""Data loading and cleaning for the churn project.

I fixed the pandas issue from the old code here. TotalCharges has blank
strings for new customers, and Churn has to be mapped to 0/1 explicitly
instead of relying on dtype checks that changed in pandas 3.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
DROP = ["customerID"]


def load_data(path=RAW):
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    df["churn"] = (df["Churn"] == "Yes").astype(int)
    # a couple of simple features that help the model
    df["tenure_group"] = pd.cut(
        df["tenure"], bins=[-1, 6, 12, 24, 48, 100],
        labels=["0-6m", "7-12m", "1-2y", "2-4y", "4y+"]).astype(str)
    df["charges_per_tenure_month"] = df["TotalCharges"] / (df["tenure"] + 1)
    df["has_internet"] = (df["InternetService"] != "No").astype(int)
    service_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                    "TechSupport", "StreamingTV", "StreamingMovies"]
    df["service_count"] = (df[service_cols] == "Yes").sum(axis=1)
    return df


def feature_columns(df):
    cols = [c for c in df.columns if c not in DROP + ["Churn", "churn"]]
    numeric = [c for c in cols if c in NUMERIC + ["charges_per_tenure_month", "has_internet", "service_count"]]
    categorical = [c for c in cols if c not in numeric]
    return numeric, categorical
