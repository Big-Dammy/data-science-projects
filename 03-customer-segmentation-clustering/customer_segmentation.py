"""Customer segmentation with K-Means implemented in NumPy (RFM features).

Synthetic (seeded) e-commerce customers. K is chosen by the elbow method and
segments are profiled in business terms (recency, frequency, monetary value).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

rng = np.random.default_rng(11)
OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

# Four latent customer types, mixed together without labels
groups = [
    # n, recency(days), frequency(orders/yr), monetary(GBP/yr)
    (900,  (18, 10),  (22, 6),  (1450, 420)),   # loyal high spenders
    (1400, (45, 22),  (9, 3),   (520, 180)),    # regulars
    (1100, (12, 7),   (2.2, 1.2), (150, 70)),   # new / occasional
    (800,  (210, 70), (3.5, 1.6), (260, 120)),  # lapsed
]
rows = []
for count, rec, freq, mon in groups:
    rows.append(np.column_stack([
        rng.normal(*rec, count).clip(1, 400),
        rng.normal(*freq, count).clip(1, 45),
        rng.normal(*mon, count).clip(20, 3200),
    ]))
X = np.vstack(rows)
rng.shuffle(X)
features = ["recency_days", "frequency_orders", "monetary_gbp"]
df = pd.DataFrame(X, columns=features)

# Log-transform skewed monetary/frequency, then standardise
Z = np.column_stack([X[:, 0], np.log1p(X[:, 1]), np.log1p(X[:, 2])])
Z = (Z - Z.mean(0)) / Z.std(0)


def kmeans(Z, k, seed=0, iters=100):
    r = np.random.default_rng(seed)
    centres = Z[r.choice(len(Z), k, replace=False)].copy()
    labels = np.zeros(len(Z), dtype=int)
    for _ in range(iters):
        dist = ((Z[:, None, :] - centres[None]) ** 2).sum(2)
        new = dist.argmin(1)
        if (new == labels).all():
            labels = new; break
        labels = new
        for j in range(k):
            if (labels == j).any():
                centres[j] = Z[labels == j].mean(0)
    inertia = float(((Z - centres[labels]) ** 2).sum())
    return labels, centres, inertia


elbow = {k: round(kmeans(Z, k, seed=3)[2], 1) for k in range(2, 9)}
labels, centres, inertia = kmeans(Z, 4, seed=3)
df["segment"] = labels

profile = df.groupby("segment").agg(
    customers=("recency_days", "size"),
    avg_recency_days=("recency_days", "mean"),
    avg_frequency=("frequency_orders", "mean"),
    avg_monetary_gbp=("monetary_gbp", "mean"),
).round(1)


def name_segment(row):
    if row.avg_monetary_gbp > 900: return "Loyal high spenders"
    if row.avg_recency_days > 120: return "Lapsed - win back"
    if row.avg_frequency < 4: return "New / occasional"
    return "Regulars"


profile["segment_name"] = profile.apply(name_segment, axis=1)
metrics = {
    "dataset": "synthetic e-commerce customers (seed 11)",
    "n_customers": int(len(df)),
    "elbow_inertia_by_k": elbow,
    "chosen_k": 4, "inertia": round(inertia, 1),
    "segments": {row.segment_name: {
        "customers": int(row.customers),
        "avg_recency_days": float(row.avg_recency_days),
        "avg_frequency_orders": float(row.avg_frequency),
        "avg_monetary_gbp": float(row.avg_monetary_gbp),
    } for row in profile.itertuples()},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].plot(list(elbow), list(elbow.values()), "o-", color="#2563eb")
axes[0].set_xlabel("k (number of segments)"); axes[0].set_ylabel("Inertia")
axes[0].set_title("Elbow method")
for seg, sub in df.groupby("segment"):
    axes[1].scatter(sub.recency_days, sub.monetary_gbp, s=7, alpha=0.5,
                    label=profile.loc[seg, "segment_name"])
axes[1].set_xlabel("Recency (days since last order)")
axes[1].set_ylabel("Annual spend (GBP)")
axes[1].set_title("Segments: recency vs spend (synthetic data)")
axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "segments.png", dpi=150); plt.close()
