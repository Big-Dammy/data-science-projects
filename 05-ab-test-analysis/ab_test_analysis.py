"""A/B test analysis: two-proportion z-test, confidence intervals, power.

Simulated (seeded) checkout experiment: control vs a redesigned checkout.
Shows the full decision workflow - sample-size planning, significance,
effect-size interval, revenue impact, and why peeking early is dangerous.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(5)
OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)


def norm_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def required_sample(p1, mde, alpha=0.05, power=0.8):
    """Per-group n to detect absolute lift `mde` from baseline p1."""
    z_a, z_b = 1.959964, 0.841621
    p2 = p1 + mde
    p_bar = (p1 + p2) / 2
    num = (z_a * math.sqrt(2 * p_bar * (1 - p_bar))
           + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / mde ** 2)


# --- Experiment: true conversion 10.0% control vs 11.2% treatment ------------
n_per_group = 9000
conv_a = rng.binomial(n_per_group, 0.100)
conv_b = rng.binomial(n_per_group, 0.112)
p_a, p_b = conv_a / n_per_group, conv_b / n_per_group
lift = p_b - p_a
p_pool = (conv_a + conv_b) / (2 * n_per_group)
se_pool = math.sqrt(p_pool * (1 - p_pool) * 2 / n_per_group)
z = lift / se_pool
p_value = 2 * (1 - norm_cdf(abs(z)))
se_diff = math.sqrt(p_a * (1 - p_a) / n_per_group + p_b * (1 - p_b) / n_per_group)
ci_low, ci_high = lift - 1.96 * se_diff, lift + 1.96 * se_diff

avg_order_gbp = 64.0
monthly_visitors = 180_000
extra_orders = lift * monthly_visitors
extra_revenue = extra_orders * avg_order_gbp

# --- Peeking simulation: stopping at the first p<0.05 inflates false positives
false_positive_peek = 0
trials = 400
for t in range(trials):
    r = np.random.default_rng(1000 + t)
    a = np.cumsum(r.random(9000) < 0.10); b = np.cumsum(r.random(9000) < 0.10)
    for day_end in range(1000, 9001, 1000):          # 9 daily peeks, no real effect
        pa, pb = a[day_end - 1] / day_end, b[day_end - 1] / day_end
        pp = (a[day_end - 1] + b[day_end - 1]) / (2 * day_end)
        se = math.sqrt(max(pp * (1 - pp) * 2 / day_end, 1e-12))
        if abs(pb - pa) / se > 1.96:
            false_positive_peek += 1
            break

metrics = {
    "dataset": "simulated checkout A/B test (seed 5)",
    "visitors_per_group": n_per_group,
    "control_conversion": round(float(p_a), 4),
    "treatment_conversion": round(float(p_b), 4),
    "absolute_lift_pp": round(float(lift * 100), 3),
    "relative_lift_percent": round(float(lift / p_a * 100), 2),
    "z_statistic": round(float(z), 3),
    "p_value": round(float(p_value), 5),
    "lift_95ci_pp": [round(float(ci_low * 100), 3), round(float(ci_high * 100), 3)],
    "sample_needed_per_group_for_1pp_lift": required_sample(0.10, 0.01),
    "estimated_extra_orders_per_month": round(float(extra_orders)),
    "estimated_extra_revenue_gbp_per_month": round(float(extra_revenue)),
    "peeking_false_positive_rate_9_daily_checks": round(false_positive_peek / trials, 3),
    "decision": "Ship treatment" if p_value < 0.05 and lift > 0 else "Do not ship",
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].bar(["Control", "Treatment"], [p_a * 100, p_b * 100], color=["#94a3b8", "#2563eb"])
axes[0].set_ylabel("Conversion rate (%)"); axes[0].set_title("Checkout conversion by group")
axes[1].errorbar([0], [lift * 100], yerr=[[lift * 100 - ci_low * 100],
                                           [ci_high * 100 - lift * 100]],
                 fmt="o", color="#2563eb", capsize=6)
axes[1].axhline(0, color="red", ls="--")
axes[1].set_xlim(-0.6, 0.6); axes[1].set_xticks([])
axes[1].set_ylabel("Lift (percentage points)")
axes[1].set_title("Lift with 95% confidence interval")
plt.tight_layout(); plt.savefig(OUT / "ab_test_results.png", dpi=150); plt.close()
