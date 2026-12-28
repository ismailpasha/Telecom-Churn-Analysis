# Model card - churn model

Data: IBM Telco Customer Churn, 7,043 customers, churn rate 26.5%.
Split: 80% train, 20% test, stratified. Models compared with 5-fold
cross validation on the training set.

Models tried: Logistic Regression, Random Forest, XGBoost, LightGBM.
Best CV ROC AUC was Logistic Regression at 0.848. Test ROC AUC 0.846,
PR AUC 0.658, F1 0.622 at 0.5 threshold. XGBoost had better accuracy
and Brier score but slightly lower ROC AUC, so I kept the ranking
metric as the deciding one and used XGBoost only for SHAP explanation.

Calibration: isotonic calibration on the best model. Probabilities
are used for risk bands and the retention threshold, so calibration
matters more than the 0.5 accuracy number.

Threshold: 0.55 from expected profit, assuming offer cost $50, save
rate 20%, customer value = 6 months of charges. These are assumptions,
not measured campaign results.

Limits:
- This is one snapshot dataset, no time based split is possible.
- Churn reasons are not in the data, SHAP shows association only.
- Save rate and offer cost need real campaign data before spending.
- Check performance by contract type and senior citizen group before
  using the scores for real offers.
