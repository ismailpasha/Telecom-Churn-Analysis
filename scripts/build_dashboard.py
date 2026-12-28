"""Trains the models and builds the dashboard images and reports.

Run: python scripts/build_dashboard.py
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dashboard import build_all
from src.prep import ROOT
from src.train import run_experiment


def main():
    r = run_experiment()
    print(r["results"].round(4).to_string(index=False))
    print("Best model:", r["best_name"], "| profit threshold:", round(r["best_threshold"], 2))
    reports = ROOT / "outputs" / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    r["results"].to_csv(reports / "model_comparison.csv", index=False)
    r["lift"].to_csv(reports / "lift_by_decile.csv", index=False)
    r["profit"].to_csv(reports / "threshold_profit.csv", index=False)
    scored = r["scored"].sort_values("churn_prob", ascending=False)
    scored[["customerID", "Contract", "InternetService", "tenure", "MonthlyCharges",
            "churn_prob", "risk_band", "revenue_at_risk"]].to_csv(
        reports / "customer_risk_scores.csv", index=False)
    for path in build_all(r):
        print("Wrote", path)


if __name__ == "__main__":
    main()
