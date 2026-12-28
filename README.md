# Telecom Customer Churn Prediction

I used the IBM Telco Customer Churn dataset for this project. It has
7,043 customers and the churn rate is 26.5%. The goal is not only to
predict churn, but also to check if the probabilities are honest and
which customers are worth contacting with a retention offer.

## Models

I compared four models with the same train/test split and 5-fold cross
validation on the training data.

| Model | CV ROC AUC | Test ROC AUC | Test PR AUC | F1 | Accuracy | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.848 | 0.846 | 0.658 | 0.622 | 0.742 | 0.165 |
| Random Forest | 0.844 | 0.841 | 0.650 | 0.631 | 0.773 | 0.151 |
| XGBoost | 0.842 | 0.839 | 0.651 | 0.579 | 0.798 | 0.138 |
| LightGBM | 0.833 | 0.829 | 0.626 | 0.570 | 0.789 | 0.144 |

Logistic regression had the best ROC AUC, so I used it as the main
model and calibrated its probabilities with isotonic calibration.
XGBoost is used for the SHAP explanation page.

## Dashboard pages

![Model Comparison](outputs/figures/01-model-comparison.png)

![Calibration and Lift](outputs/figures/02-calibration-and-lift.png)

![Why Customers Churn](outputs/figures/03-why-customers-churn.png)

![Customer Risk Segments](outputs/figures/04-customer-risk-segments.png)

![Retention Economics](outputs/figures/05-retention-economics.png)

## Things I found

1. Contract type is the biggest signal. Month-to-month customers churn
   at 43%, one year at 11% and two year at 3%.

2. Fibre optic customers churn at 42%, much higher than DSL at 19%.
   No online security and no tech support also push churn up in the
   SHAP chart.

3. New customers are the risky ones. Churn is 53% in the first
   6 months and drops to 10% after 4 years.

4. The riskiest 10% of customers contain 29% of all churners.
   The top 20% contains about 51%. So contacting the riskiest
   customers first is much better than random contacting.

5. With my assumptions (offer cost $50, save rate 20%, customer value
   = 6 months of charges), the best contact threshold is 0.55.
   On the test set that means contacting 259 customers for about
   $4,555 expected profit. If the save rate is only 10% or the offer
   costs $100, the same campaign loses money, so the assumptions
   matter a lot. The sensitivity chart is on page 5.

## Notes on the code

- TotalCharges has blank values for new customers. I convert it with
  pd.to_numeric and fill blanks with 0.
- Churn is mapped to 0/1 explicitly. My old code broke on pandas 3
  because of dtype checks, that is fixed in src/prep.py.
- Extra features: tenure group, service count, has internet, and
  total charges per tenure month.
- Customer risk scores for all customers are saved in
  outputs/reports/customer_risk_scores.csv.
- Model details and limits are in docs/model_card.md.

## Running the code

```
pip install -r requirements.txt
python scripts/build_dashboard.py
python -m unittest discover -s tests -v
```

## Folder structure

```
data/raw/          original csv
docs/              model card
notebooks/         exploration notebook
outputs/figures/   dashboard pages
outputs/reports/   model comparison, lift, threshold, risk scores
scripts/           build_dashboard.py
src/               prep, train and dashboard code, plus older modules
tests/             checks for data and model results
```

## Tools used

Python, scikit-learn, XGBoost, LightGBM, SHAP, matplotlib

Mohammed Ismail Pasha
GitHub: https://github.com/ISMAILPASHA
LinkedIn: https://www.linkedin.com/in/ismail-pasha-368722378
