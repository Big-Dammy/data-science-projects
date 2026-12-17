"""Customer churn prediction with logistic regression implemented in NumPy.

Data is synthetic (seeded) and labelled as such: it mimics a telecom
subscription business so the full pipeline - generation, scaling, training,
thresholding and evaluation - can be reproduced without external files.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

# --- Synthetic customer base -------------------------------------------------
n = 6000
tenure = rng.gamma(2.2, 14, n).clip(1, 72)                 # months
monthly = rng.normal(58, 22, n).clip(15, 130)              # GBP / month
support_calls = rng.poisson(1.4, n)
late_payments = rng.poisson(0.7, n)
contract = rng.choice([0, 1], n, p=[0.55, 0.45])           # 1 = annual contract
usage_gb = rng.gamma(3.0, 18, n).clip(1, 300)

logit = (-0.9 - 0.045 * tenure + 0.022 * monthly + 0.55 * support_calls
         + 0.65 * late_payments - 1.25 * contract - 0.004 * usage_gb)
p_true = 1 / (1 + np.exp(-logit))
churn = (rng.random(n) < p_true).astype(int)

features = ["tenure_months", "monthly_charge", "support_calls",
            "late_payments", "annual_contract", "usage_gb"]
X = np.column_stack([tenure, monthly, support_calls, late_payments, contract, usage_gb])
df = pd.DataFrame(X, columns=features)
df["churn"] = churn

# --- Train/test split, scaling, logistic regression (gradient descent) -------
idx = rng.permutation(n)
train, test = idx[:4500], idx[4500:]
mu, sd = X[train].mean(0), X[train].std(0)
Xtr = np.column_stack([np.ones(len(train)), (X[train] - mu) / sd])
Xte = np.column_stack([np.ones(len(test)), (X[test] - mu) / sd])
ytr, yte = churn[train].astype(float), churn[test]

w = np.zeros(Xtr.shape[1])
for _ in range(2000):
    p = 1 / (1 + np.exp(-Xtr @ w))
    grad = Xtr.T @ (p - ytr) / len(ytr) + 0.001 * np.r_[0, w[1:]]
    w -= 0.5 * grad

prob = 1 / (1 + np.exp(-Xte @ w))
pred = (prob >= 0.5).astype(int)
tp = int(((pred == 1) & (yte == 1)).sum()); fp = int(((pred == 1) & (yte == 0)).sum())
fn = int(((pred == 0) & (yte == 1)).sum()); tn = int(((pred == 0) & (yte == 0)).sum())
precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
f1 = 2 * precision * recall / max(precision + recall, 1e-9)
accuracy = (tp + tn) / len(yte)

# ROC-AUC via rank statistic
order = np.argsort(prob); ranks = np.empty(len(prob)); ranks[order] = np.arange(1, len(prob) + 1)
pos, neg = yte.sum(), len(yte) - yte.sum()
auc = float((ranks[yte == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))

metrics = {
    "dataset": "synthetic telecom customers (seed 42)",
    "n_customers": n, "churn_rate": round(float(churn.mean()), 4),
    "test_accuracy": round(float(accuracy), 4),
    "precision": round(float(precision), 4), "recall": round(float(recall), 4),
    "f1": round(float(f1), 4), "roc_auc": round(auc, 4),
    "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    "standardised_coefficients": {f: round(float(c), 3) for f, c in zip(features, w[1:])},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))

# --- Chart: churn rate by predicted-risk decile ------------------------------
decile = pd.qcut(prob, 10, labels=False)
rates = pd.Series(yte).groupby(decile).mean()
plt.figure(figsize=(7, 4))
plt.bar(range(1, 11), rates.values * 100, color="#2563eb")
plt.xlabel("Predicted-risk decile (1 = lowest risk)")
plt.ylabel("Actual churn rate (%)")
plt.title("Churn model calibration by risk decile (synthetic data)")
plt.tight_layout(); plt.savefig(OUT / "risk_deciles.png", dpi=150); plt.close()
