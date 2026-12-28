"""Makes the five dashboard images in outputs/figures.

Dark theme for this project so it does not look like my other
dashboards. Charts are model charts (ROC, calibration, lift, SHAP,
profit curve), not the sales charts from the other projects.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import (confusion_matrix, precision_recall_curve, roc_curve)

from .prep import ROOT
from .train import get_models, make_pipeline

FIG = ROOT / "outputs" / "figures"
BG = "#14181F"
PANEL = "#1E242E"
TEXT = "#E8ECF1"
MUTED = "#9AA7B4"
ORANGE = "#F2762E"
CYAN = "#35C4D8"
GREEN = "#4CC38A"
RED = "#E5484D"
YELLOW = "#F5C518"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": "#333D4A"})


def page(title, subtitle):
    fig = plt.figure(figsize=(16, 9), dpi=200)
    fig.patch.set_facecolor(BG)
    fig.patches.append(plt.Rectangle((0, 0.885), 1, 0.115, transform=fig.transFigure,
                                     facecolor="#0D1015", edgecolor="none", zorder=0))
    fig.patches.append(plt.Rectangle((0, 0.878), 1, 0.007, transform=fig.transFigure,
                                     facecolor=ORANGE, edgecolor="none", zorder=0))
    fig.text(0.035, 0.968, title, fontsize=24, fontweight="bold", color=TEXT, va="top")
    fig.text(0.035, 0.925, subtitle, fontsize=12, color=MUTED, va="top")
    fig.text(0.965, 0.955, "TELECOM CHURN ML", fontsize=11, fontweight="bold",
             color=ORANGE, ha="right", va="top")
    fig.text(0.035, 0.025, "Data: IBM Telco Customer Churn, 7,043 customers  -  Test set is 20% held out, models compared with 5-fold CV",
             fontsize=9.5, color=MUTED)
    return fig


def style(ax, title=None):
    ax.set_facecolor(PANEL)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(color="#333D4A", lw=0.7); ax.set_axisbelow(True)
    ax.tick_params(labelsize=10)
    if title:
        ax.set_title(title, fontsize=13, fontweight="bold", color=TEXT, loc="left", pad=12)


def kpi(fig, x, label, value, note, colour=ORANGE):
    fig.patches.append(FancyBboxPatch((x, 0.728), 0.145, 0.125,
                                      boxstyle="round,pad=0.004,rounding_size=0.012",
                                      facecolor=PANEL, edgecolor="#333D4A",
                                      transform=fig.transFigure, zorder=0))
    fig.text(x + 0.012, 0.828, label.upper(), fontsize=9.5, color=MUTED, fontweight="bold")
    fig.text(x + 0.012, 0.798, value, fontsize=20, fontweight="bold", color=colour)
    fig.text(x + 0.012, 0.755, note, fontsize=9.5, color=MUTED)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def page_models(r):
    fig = page("Model Comparison", "Four models, same data split, 5-fold cross validation on the training set")
    res = r["results"]; best = res.iloc[0]
    cards = [("Best model", r["best_name"].split()[0], r["best_name"]),
             ("CV ROC AUC", f"{best.cv_roc_auc:.3f}", "5-fold, training data"),
             ("Test ROC AUC", f"{best.test_roc_auc:.3f}", "held out 20%"),
             ("Test PR AUC", f"{best.test_pr_auc:.3f}", "churn rate is 26.5%"),
             ("F1 score", f"{best.test_f1:.3f}", "at 0.5 threshold"),
             ("Brier score", f"{best.brier:.3f}", "lower is better")]
    for i, (label, value, note) in enumerate(cards):
        kpi(fig, 0.035 + i * 0.157, label, value, note,
            colour=[ORANGE, CYAN, CYAN, GREEN, YELLOW, TEXT][i])

    ax = fig.add_axes([0.055, 0.40, 0.42, 0.28]); style(ax, "Model scores on the test set")
    metrics = ["test_roc_auc", "test_pr_auc", "test_f1", "test_accuracy"]
    labels = ["ROC AUC", "PR AUC", "F1", "Accuracy"]
    x = np.arange(len(res)); width = 0.19
    for j, (m, lab) in enumerate(zip(metrics, labels)):
        ax.bar(x + (j - 1.5) * width, res[m], width=width, label=lab,
               color=[ORANGE, CYAN, GREEN, YELLOW][j])
    ax.set_xticks(x, [n.replace(" ", "\n") for n in res["model"]], fontsize=9)
    ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper center",
                                 bbox_to_anchor=(0.5, -0.22))

    ax = fig.add_axes([0.55, 0.40, 0.19, 0.28]); style(ax, "ROC curve, best model")
    fpr, tpr, _ = roc_curve(r["y_test"], r["cal_prob"])
    ax.plot(fpr, tpr, color=ORANGE, lw=2.6)
    ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1.2)
    ax.fill_between(fpr, tpr, alpha=0.15, color=ORANGE)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")

    ax = fig.add_axes([0.79, 0.40, 0.175, 0.28]); style(ax, "Precision-recall")
    prec, rec, _ = precision_recall_curve(r["y_test"], r["cal_prob"])
    ax.plot(rec, prec, color=CYAN, lw=2.6)
    ax.axhline(r["y_test"].mean(), color=MUTED, ls="--", lw=1.2)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1)

    ax = fig.add_axes([0.055, 0.10, 0.91, 0.22]); ax.axis("off"); ax.set_facecolor(PANEL)
    ax.set_title("Full results table (stakeholders can check every number here)",
                 fontsize=13, fontweight="bold", color=TEXT, loc="left", pad=14)
    cell_text = [[row.model, f"{row.cv_roc_auc:.3f}", f"{row.test_roc_auc:.3f}",
                  f"{row.test_pr_auc:.3f}", f"{row.test_f1:.3f}",
                  f"{row.test_accuracy:.3f}", f"{row.brier:.3f}"] for row in res.itertuples()]
    tbl = ax.table(cellText=cell_text,
                   colLabels=["Model", "CV ROC AUC", "Test ROC AUC", "Test PR AUC", "F1", "Accuracy", "Brier"],
                   loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1, 1.7)
    for (row_i, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#333D4A"); cell.set_text_props(color=TEXT)
        if row_i == 0:
            cell.set_facecolor("#0D1015"); cell.set_text_props(color=ORANGE, fontweight="bold")
        elif row_i == 1:
            cell.set_facecolor("#2A2118")
        else:
            cell.set_facecolor(PANEL)
    return save(fig, "01-model-comparison.png")


def page_calibration(r):
    from sklearn.calibration import calibration_curve
    fig = page("Calibration and Lift", "Are the predicted probabilities honest, and how much churn do we catch by contacting the riskiest customers first")
    ax = fig.add_axes([0.055, 0.48, 0.42, 0.36]); style(ax, "Calibration curve, raw vs calibrated")
    for prob, label, colour in [(r["raw_prob"], "Before calibration", MUTED),
                                (r["cal_prob"], "After isotonic calibration", ORANGE)]:
        frac, mean_pred = calibration_curve(r["y_test"], prob, n_bins=10)
        ax.plot(mean_pred, frac, marker="o", lw=2.4, color=colour, label=label)
    ax.plot([0, 1], [0, 1], color=TEXT, ls="--", lw=1.2, label="Perfect")
    ax.set_xlabel("Predicted churn probability"); ax.set_ylabel("Actual churn rate")
    ax.legend(frameon=False, fontsize=9.5)

    lift = r["lift"]
    ax = fig.add_axes([0.55, 0.48, 0.415, 0.36]); style(ax, "Lift by decile (1 = riskiest 10%)")
    ax.bar(lift["decile"].astype(str), lift["lift"], color=[ORANGE if v >= 1 else "#3A4656" for v in lift["lift"]])
    ax.axhline(1, color=TEXT, ls="--", lw=1.4)
    for i, v in enumerate(lift["lift"]):
        ax.text(i, v + 0.07, f"{v:.1f}x", ha="center", fontsize=9.5, fontweight="bold", color=TEXT)
    ax.set_xlabel("Decile"); ax.set_ylabel("Lift vs average churn rate")

    ax = fig.add_axes([0.055, 0.10, 0.42, 0.28]); style(ax, "Gains chart, churners caught")
    ax.plot([0] + list(lift["decile"] * 10), [0] + list(lift["cum_churners_pct"]),
            color=CYAN, lw=2.8, marker="o")
    ax.plot([0, 100], [0, 100], color=MUTED, ls="--", lw=1.2)
    ax.fill_between([0] + list(lift["decile"] * 10), [0] + list(lift["cum_churners_pct"]),
                    [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100], color=CYAN, alpha=0.15)
    top20 = lift.iloc[1]["cum_churners_pct"]
    ax.annotate(f"Top 20% catches {top20:.0f}% of churners", (20, top20),
                textcoords="offset points", xytext=(12, -18), fontsize=10.5,
                fontweight="bold", color=TEXT, arrowprops=dict(arrowstyle="->", color=TEXT))
    ax.set_xlabel("% of customers contacted"); ax.set_ylabel("% of churners caught")

    pred = (r["cal_prob"] >= r["best_threshold"]).astype(int)
    cm = confusion_matrix(r["y_test"], pred)
    ax = fig.add_axes([0.55, 0.10, 0.415, 0.28]); ax.set_facecolor(PANEL)
    ax.set_title(f"Confusion matrix at profit threshold {r['best_threshold']:.2f}",
                 fontsize=13, fontweight="bold", color=TEXT, loc="left", pad=12)
    ax.imshow(cm, cmap="Oranges")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=16,
                    fontweight="bold", color="#14181F" if cm[i, j] > cm.max() / 2 else TEXT)
    ax.set_xticks([0, 1], ["Predicted stay", "Predicted churn"])
    ax.set_yticks([0, 1], ["Actual stay", "Actual churn"])
    return save(fig, "02-calibration-and-lift.png")


def page_explain(r):
    fig = page("Why Customers Churn", "SHAP values from the XGBoost model, so each feature push can be checked")
    pipe = make_pipeline(get_models()["XGBoost"], r["numeric"], r["categorical"])
    pipe.fit(r["X_train"], r["y_train"])
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    X_test_t = prep.transform(r["X_test"])
    if hasattr(X_test_t, "toarray"):
        X_test_t = X_test_t.toarray()
    names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_t)
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:12]

    ax = fig.add_axes([0.16, 0.48, 0.32, 0.36]); style(ax, "Top features by SHAP impact")
    ax.barh([names[i] for i in order][::-1], mean_abs[order][::-1], color=ORANGE)
    ax.set_xlabel("Mean |SHAP value|"); ax.tick_params(labelsize=9)

    ax = fig.add_axes([0.58, 0.48, 0.385, 0.36]); style(ax, "SHAP summary, each dot is a customer")
    rng = np.random.default_rng(42)
    for row, i in enumerate(order[:10]):
        vals = shap_values[:, i]
        sample = rng.choice(len(vals), size=min(300, len(vals)), replace=False)
        feature_vals = X_test_t[sample, i]
        colours = np.where(feature_vals > np.median(feature_vals), RED, CYAN)
        ax.scatter(vals[sample], np.full(len(sample), row) + rng.normal(0, 0.09, len(sample)),
                   s=7, c=colours, alpha=0.55)
    ax.set_yticks(range(10), [names[i] for i in order[:10]], fontsize=9)
    ax.invert_yaxis(); ax.axvline(0, color=TEXT, lw=1.2)
    ax.set_xlabel("SHAP value (right = pushes towards churn)")

    df = r["df"]
    churn_by = {}
    for col in ["Contract", "InternetService", "PaymentMethod"]:
        churn_by[col] = df.groupby(col)["churn"].mean() * 100
    ax = fig.add_axes([0.145, 0.10, 0.33, 0.28]); style(ax, "Churn rate by contract and internet type")
    labels, values, colours = [], [], []
    for col, series in list(churn_by.items())[:2]:
        for k, v in series.items():
            labels.append(f"{col}: {k}"); values.append(v)
            colours.append(ORANGE if col == "Contract" else CYAN)
    order2 = np.argsort(values)
    ax.barh([labels[i] for i in order2], [values[i] for i in order2],
            color=[colours[i] for i in order2])
    for i, v in enumerate([values[i] for i in order2]):
        ax.text(v + 0.6, i, f"{v:.0f}%", va="center", fontsize=9.5, color=TEXT)
    ax.set_xlabel("Churn rate %"); ax.tick_params(labelsize=9)
    ax.set_xlim(0, max(values) * 1.18)

    tenure_churn = (df.groupby("tenure_group", observed=True)["churn"].mean() * 100).reindex(["0-6m", "7-12m", "1-2y", "2-4y", "4y+"])
    ax = fig.add_axes([0.58, 0.10, 0.385, 0.28]); style(ax, "Churn rate falls as tenure grows")
    ax.plot(tenure_churn.index, tenure_churn.values, color=ORANGE, lw=3, marker="o", ms=8)
    ax.fill_between(range(len(tenure_churn)), tenure_churn.values, color=ORANGE, alpha=0.18)
    for i, v in enumerate(tenure_churn.values):
        ax.text(i, v + 1.2, f"{v:.0f}%", ha="center", fontsize=10, fontweight="bold", color=TEXT)
    ax.set_ylabel("Churn rate %"); ax.set_xlabel("Tenure group"); ax.set_ylim(0, tenure_churn.max() * 1.25)
    return save(fig, "03-why-customers-churn.png")


def page_risk(r):
    fig = page("Customer Risk Segments", "Every customer scored, grouped into risk bands with revenue at risk")
    scored = r["scored"]
    bands = scored.groupby("risk_band", observed=True).agg(
        customers=("churn", "size"), revenue_at_risk=("revenue_at_risk", "sum"),
        monthly=("MonthlyCharges", "sum"), avg_prob=("churn_prob", "mean"))
    ax = fig.add_axes([0.035, 0.465, 0.46, 0.39]); ax.set_facecolor(PANEL)
    ax.set_title("Customers by risk band", fontsize=13, fontweight="bold", color=TEXT, loc="left", pad=12)
    wedges, _ = ax.pie(bands["customers"], colors=[GREEN, YELLOW, ORANGE, RED],
                       startangle=90, counterclock=False,
                       wedgeprops=dict(width=0.45, edgecolor=BG, linewidth=2))
    ax.text(0, 0, f"{len(scored):,}\ncustomers", ha="center", va="center",
            fontsize=12, fontweight="bold", color=TEXT)
    ax.legend(wedges, [f"{b}: {n:,} ({n / len(scored) * 100:.0f}%)"
                       for b, n in zip(bands.index, bands["customers"])],
              loc="center left", bbox_to_anchor=(0.95, 0.5), frameon=False, fontsize=10,
              labelcolor=TEXT)

    ax = fig.add_axes([0.58, 0.48, 0.385, 0.36]); style(ax, "Monthly revenue at risk by band")
    ax.bar(bands.index.astype(str), bands["revenue_at_risk"] / 1000,
           color=[GREEN, YELLOW, ORANGE, RED])
    for i, v in enumerate(bands["revenue_at_risk"]):
        ax.text(i, v / 1000 + 1.2, f"${v / 1000:.0f}K", ha="center", fontsize=10,
                fontweight="bold", color=TEXT)
    ax.set_ylabel("$ thousands per month")

    ax = fig.add_axes([0.055, 0.10, 0.42, 0.28]); style(ax, "Churn probability distribution")
    counts, edges = np.histogram(scored["churn_prob"], bins=25)
    centres = (edges[:-1] + edges[1:]) / 2
    colours = [GREEN if c < 0.2 else YELLOW if c < 0.4 else ORANGE if c < 0.6 else RED for c in centres]
    ax.bar(centres, counts, width=0.035, color=colours)
    ax.axvline(r["best_threshold"], color=TEXT, ls="--", lw=2,
               label=f"Profit threshold {r['best_threshold']:.2f}")
    ax.set_xlabel("Predicted churn probability"); ax.set_ylabel("Customers")
    ax.legend(frameon=False, fontsize=9.5)

    ax = fig.add_axes([0.58, 0.10, 0.385, 0.28]); ax.axis("off"); ax.set_facecolor(PANEL)
    ax.set_title("Risk band table", fontsize=13, fontweight="bold", color=TEXT, loc="left", pad=14)
    cell_text = [[str(b), f"{int(row.customers):,}", f"{row.avg_prob:.2f}",
                  f"${row.monthly:,.0f}", f"${row.revenue_at_risk:,.0f}"]
                 for b, row in bands.iterrows()]
    tbl = ax.table(cellText=cell_text,
                   colLabels=["Band", "Customers", "Avg prob", "Monthly charges", "Revenue at risk"],
                   loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(10.5); tbl.scale(1, 1.8)
    for (row_i, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#333D4A"); cell.set_text_props(color=TEXT)
        cell.set_facecolor("#0D1015" if row_i == 0 else PANEL)
        if row_i == 0:
            cell.set_text_props(color=ORANGE, fontweight="bold")
    return save(fig, "04-customer-risk-segments.png")


def page_retention(r):
    fig = page("Retention Economics", "Assumptions: offer cost $50, save rate 20%, customer value = 6 months of charges. Change them and the threshold moves")
    profit = r["profit"]
    ax = fig.add_axes([0.055, 0.48, 0.50, 0.36]); style(ax, "Expected profit by contact threshold (test set)")
    ax.plot(profit["threshold"], profit["expected_profit"] / 1000, color=GREEN, lw=3)
    ax.fill_between(profit["threshold"], profit["expected_profit"] / 1000, color=GREEN, alpha=0.18)
    best = profit.loc[profit["expected_profit"].idxmax()]
    ax.scatter([best["threshold"]], [best["expected_profit"] / 1000], s=110, color=ORANGE, zorder=5)
    ax.annotate(f"Best {best['threshold']:.2f}\n${best['expected_profit']:,.0f} profit\n{int(best['contacted'])} contacted",
                (best["threshold"], best["expected_profit"] / 1000),
                textcoords="offset points", xytext=(18, -8), fontsize=10.5,
                fontweight="bold", color=TEXT, arrowprops=dict(arrowstyle="->", color=TEXT))
    ax.axhline(0, color=MUTED, lw=1.2)
    ax.set_xlabel("Contact customers with churn probability at or above")
    ax.set_ylabel("Expected profit, $ thousands")

    scenarios = []
    for save_rate in [0.10, 0.20, 0.30]:
        for offer_cost in [25, 50, 100]:
            contacted = r["test_df"][r["test_df"]["churn_prob"] >= r["best_threshold"]]
            saved = (contacted["churn_prob"] * save_rate * contacted["MonthlyCharges"] * 6).sum()
            scenarios.append({"save_rate": save_rate, "offer_cost": offer_cost,
                              "profit": saved - len(contacted) * offer_cost})
    scen = pd.DataFrame(scenarios).pivot(index="save_rate", columns="offer_cost", values="profit")
    ax = fig.add_axes([0.63, 0.48, 0.335, 0.36]); ax.set_facecolor(PANEL)
    ax.set_title("Profit sensitivity, save rate vs offer cost ($)", fontsize=13,
                 fontweight="bold", color=TEXT, loc="left", pad=12)
    im = ax.imshow(scen.values / 1000, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(3), [f"${c}" for c in scen.columns])
    ax.set_yticks(range(3), [f"{int(s * 100)}%" for s in scen.index])
    ax.set_xlabel("Offer cost per customer"); ax.set_ylabel("Save rate")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"${scen.values[i, j] / 1000:.0f}K", ha="center", va="center",
                    fontsize=11, fontweight="bold", color="#14181F")
    fig.colorbar(im, ax=ax, shrink=0.85, label="$ thousands")

    queue = r["scored"].sort_values("churn_prob", ascending=False).head(1000).copy()
    queue["cum_saved"] = (queue["churn_prob"] * 0.20 * queue["MonthlyCharges"] * 6).cumsum()
    queue["cum_cost"] = np.arange(1, len(queue) + 1) * 50
    queue["cum_profit"] = queue["cum_saved"] - queue["cum_cost"]
    ax = fig.add_axes([0.055, 0.10, 0.50, 0.28]); style(ax, "Contact queue, riskiest customers first (all customers)")
    ax.plot(range(1, len(queue) + 1), queue["cum_profit"] / 1000, color=CYAN, lw=2.8)
    peak_i = int(queue["cum_profit"].idxmax())
    peak_pos = list(queue.index).index(peak_i) + 1
    ax.scatter([peak_pos], [queue.loc[peak_i, "cum_profit"] / 1000], s=100, color=ORANGE, zorder=5)
    ax.annotate(f"Peak at {peak_pos} contacts\n${queue.loc[peak_i, 'cum_profit']:,.0f}",
                (peak_pos, queue.loc[peak_i, "cum_profit"] / 1000),
                textcoords="offset points", xytext=(14, -22), fontsize=10.5,
                fontweight="bold", color=TEXT, arrowprops=dict(arrowstyle="->", color=TEXT))
    ax.set_xlabel("Customers contacted, riskiest first")
    ax.set_ylabel("Cumulative expected profit, $ thousands")

    fig.text(0.63, 0.375, "What I would do", fontsize=13, fontweight="bold", color=TEXT)
    fig.text(0.63, 0.345,
             f"- Contact customers above {r['best_threshold']:.2f} probability first.\n\n"
             "- Month-to-month and fibre customers churn most,\n  check offers for those groups first.\n\n"
             "- Track actual save rate after the first campaign\n  and update the assumptions with real numbers.",
             fontsize=11, color=MUTED, va="top")
    return save(fig, "05-retention-economics.png")


def build_all(r):
    return [page_models(r), page_calibration(r), page_explain(r),
            page_risk(r), page_retention(r)]
