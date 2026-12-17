# Customer Churn Prediction

**Question:** Which subscribers are most likely to cancel, and what drives it?

**Data:** Synthetic telecom customers (6,000 records, seed 42) generated in the
script — tenure, monthly charge, support calls, late payments, contract type
and usage, with churn drawn from a known probability model. Labelled synthetic
so the pipeline is fully reproducible without external files.

**Method:** Logistic regression implemented from scratch in NumPy (gradient
descent, L2 penalty), standardised features, 75/25 train/test split. Evaluated
with precision/recall/F1, ROC-AUC and a risk-decile calibration chart.

**Results (held-out test set):** churn rate 40.1%, accuracy 0.729,
precision 0.678, recall 0.576, F1 0.623, ROC-AUC 0.804. Strongest churn
drivers: short tenure, monthly (non-annual) contract, frequent support calls
and late payments. The decile chart shows actual churn rising steadily with
predicted risk, so the score is useful for prioritising retention offers even
though individual prediction is imperfect.

**Limitations:** Synthetic data with a logistic generating process flatters a
logistic model; real churn has unobserved drivers (competitor offers, moving
house, service outages). Threshold choice should follow retention-offer cost,
not a default 0.5.

Run: `python churn_prediction.py` → `outputs/metrics.json`, `outputs/risk_deciles.png`
