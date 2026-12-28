"""Train and compare churn models with cross validation.

Models: logistic regression, random forest, XGBoost, LightGBM.
I report ROC AUC, PR AUC, F1, Brier score and accuracy from 5-fold
cross validation, then pick the best ROC AUC model, calibrate it and
work out a profit based threshold for retention offers.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .prep import feature_columns, load_data


def make_pipeline(model, numeric, categorical):
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, class_weight="balanced",
            random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=350, max_depth=4, learning_rate=0.05, subsample=0.9,
            colsample_bytree=0.9, eval_metric="logloss", random_state=42),
        "LightGBM": LGBMClassifier(
            n_estimators=350, max_depth=-1, num_leaves=31, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, random_state=42, verbose=-1),
    }


def run_experiment(df=None):
    if df is None:
        df = load_data()
    numeric, categorical = feature_columns(df)
    X, y = df[numeric + categorical], df["churn"]
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    results, test_probs = [], {}
    for name, model in get_models().items():
        pipe = make_pipeline(model, numeric, categorical)
        cv_prob = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        test_probs[name] = prob
        pred = (prob >= 0.5).astype(int)
        results.append({
            "model": name,
            "cv_roc_auc": roc_auc_score(y_train, cv_prob),
            "test_roc_auc": roc_auc_score(y_test, prob),
            "test_pr_auc": average_precision_score(y_test, prob),
            "test_f1": f1_score(y_test, pred),
            "test_accuracy": accuracy_score(y_test, pred),
            "brier": brier_score_loss(y_test, prob),
        })
    results = pd.DataFrame(results).sort_values("cv_roc_auc", ascending=False)
    best_name = results.iloc[0]["model"]

    # calibrate the best model on the training data
    best_pipe = make_pipeline(get_models()[best_name], numeric, categorical)
    calibrated = CalibratedClassifierCV(best_pipe, method="isotonic", cv=5)
    calibrated.fit(X_train, y_train)
    cal_prob = calibrated.predict_proba(X_test)[:, 1]
    raw_prob = test_probs[best_name]

    # profit based threshold: offer cost $50, save rate 20%, customer
    # value = 6 months of charges. These are assumptions, change them
    # in one place and the threshold updates. Expected profit per contacted
    # customer = p(churn) * save_rate * value - offer_cost.
    test_df = df.loc[idx_test].copy()
    test_df["churn_prob"] = cal_prob
    thresholds = np.arange(0.05, 0.91, 0.01)
    profit_rows = []
    for t in thresholds:
        contacted = test_df[test_df["churn_prob"] >= t]
        expected_saved = (contacted["churn_prob"] * 0.20 * contacted["MonthlyCharges"] * 6).sum()
        cost = len(contacted) * 50
        profit_rows.append({"threshold": t, "contacted": len(contacted),
                            "expected_profit": expected_saved - cost,
                            "expected_saved_revenue": expected_saved, "offer_cost": cost})
    profit = pd.DataFrame(profit_rows)
    best_threshold = float(profit.loc[profit["expected_profit"].idxmax(), "threshold"])

    # lift by decile on the test set
    lift_df = test_df.sort_values("churn_prob", ascending=False).copy()
    lift_df["decile"] = pd.qcut(range(len(lift_df)), 10, labels=range(1, 11))
    lift = lift_df.groupby("decile", observed=True).agg(
        customers=("churn", "size"), churners=("churn", "sum"),
        churn_rate=("churn", "mean")).reset_index()
    lift["decile"] = lift["decile"].astype(int)
    lift["lift"] = lift["churn_rate"] / y_test.mean()
    lift["cum_churners_pct"] = lift["churners"].cumsum() / lift["churners"].sum() * 100

    # score every customer for the risk segments
    all_prob = calibrated.predict_proba(X)[:, 1]
    scored = df.copy()
    scored["churn_prob"] = all_prob
    scored["risk_band"] = pd.cut(
        scored["churn_prob"], bins=[0, 0.2, 0.4, 0.6, 1.0],
        labels=["Low", "Medium", "High", "Very high"], include_lowest=True)
    scored["revenue_at_risk"] = scored["churn_prob"] * scored["MonthlyCharges"]

    return {
        "df": df, "results": results, "best_name": best_name,
        "y_test": y_test, "raw_prob": raw_prob, "cal_prob": cal_prob,
        "test_df": test_df, "profit": profit, "best_threshold": best_threshold,
        "lift": lift, "scored": scored, "calibrated": calibrated,
        "numeric": numeric, "categorical": categorical,
        "X_test": X_test, "X_train": X_train, "y_train": y_train,
    }
