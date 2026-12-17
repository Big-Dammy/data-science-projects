"""House-price regression with ridge regression implemented in NumPy.

Synthetic (seeded) housing data with a known price-generating process, so
coefficient recovery and out-of-sample error can be checked honestly.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

n = 4000
area = rng.normal(105, 38, n).clip(35, 260)                # sq metres
bedrooms = np.clip(np.round(area / 38 + rng.normal(0, 0.7, n)), 1, 6)
bathrooms = np.clip(np.round(bedrooms * 0.55 + rng.normal(0, 0.5, n)), 1, 4)
age_years = rng.gamma(2.0, 18, n).clip(0, 110)
distance_centre = rng.gamma(2.4, 3.2, n).clip(0.3, 25)     # km
garden = rng.choice([0, 1], n, p=[0.45, 0.55])
energy_rating = np.clip(np.round(5 - age_years / 28 + rng.normal(0, 0.9, n)), 1, 7)

price_k = (62 + 2.35 * area + 11.5 * bedrooms + 14.0 * bathrooms
           - 0.55 * age_years - 4.6 * distance_centre + 16.0 * garden
           + 6.5 * energy_rating + rng.normal(0, 26, n))   # GBP thousands
price_k = np.clip(price_k, 55, None)

features = ["area_sqm", "bedrooms", "bathrooms", "age_years",
            "distance_centre_km", "garden", "energy_rating"]
X = np.column_stack([area, bedrooms, bathrooms, age_years,
                     distance_centre, garden, energy_rating])
y = price_k

idx = rng.permutation(n); train, test = idx[:3000], idx[3000:]
mu, sd = X[train].mean(0), X[train].std(0)
Xtr = np.column_stack([np.ones(len(train)), (X[train] - mu) / sd])
Xte = np.column_stack([np.ones(len(test)), (X[test] - mu) / sd])

lam = 10.0
penalty = lam * np.eye(Xtr.shape[1]); penalty[0, 0] = 0
w = np.linalg.solve(Xtr.T @ Xtr + penalty, Xtr.T @ y[train])
pred = Xte @ w
resid = y[test] - pred
mae = float(np.mean(np.abs(resid))); rmse = float(np.sqrt(np.mean(resid ** 2)))
r2 = float(1 - np.sum(resid ** 2) / np.sum((y[test] - y[test].mean()) ** 2))
mape = float(np.mean(np.abs(resid / y[test])) * 100)
baseline_mae = float(np.mean(np.abs(y[test] - y[train].mean())))

# Coefficients back on original units (GBP thousands per unit)
coef = {f: round(float(c / s), 3) for f, c, s in zip(features, w[1:], sd)}
metrics = {
    "dataset": "synthetic housing sales (seed 7)",
    "n_properties": n, "median_price_gbp_k": round(float(np.median(y)), 1),
    "test_mae_gbp_k": round(mae, 2), "test_rmse_gbp_k": round(rmse, 2),
    "test_mape_percent": round(mape, 2), "test_r2": round(r2, 4),
    "mean_baseline_mae_gbp_k": round(baseline_mae, 2),
    "coefficients_gbp_k_per_unit": coef,
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))

plt.figure(figsize=(6.5, 5))
plt.scatter(y[test], pred, s=8, alpha=0.45, color="#2563eb")
lims = [min(y[test].min(), pred.min()), max(y[test].max(), pred.max())]
plt.plot(lims, lims, "r--", lw=1.2, label="Perfect prediction")
plt.xlabel("Actual price (GBP thousands)"); plt.ylabel("Predicted price (GBP thousands)")
plt.title("Ridge regression: predicted vs actual (synthetic data)")
plt.legend(); plt.tight_layout()
plt.savefig(OUT / "predicted_vs_actual.png", dpi=150); plt.close()
