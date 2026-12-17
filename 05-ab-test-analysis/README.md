# A/B Test Analysis

**Question:** Did a redesigned checkout actually improve conversion, by how
much, and what is it worth — and how large must a test be to trust the answer?

**Data:** Simulated experiment (seed 5): 9,000 visitors per group, true
conversion 10.0% control vs 11.2% treatment, £64 average order value.

**Method:** Two-proportion z-test, 95% confidence interval for the lift,
sample-size/power calculation for planning, revenue translation, and a
simulation of "peeking" (checking daily and stopping at the first p < 0.05).

**Results:** Control 9.83% vs treatment 11.49% — lift +1.66 percentage points
(+16.8% relative), 95% CI [+0.75, +2.56]pp, z = 3.60, p = 0.0003.
Decision: ship. At 180k monthly visitors that lift is worth roughly
2,980 extra orders / £191k revenue per month (point estimate; the CI lower
bound still implies a clearly positive gain). Planning note: detecting a
1pp lift from a 10% baseline at 80% power needs ~14,751 visitors per group —
more than this test had, so smaller true effects could have been missed.
Peeking simulation: with no real effect, 9 daily checks produced a false
"significant" result 20% of the time versus the nominal 5%.

**Limitations:** Simulated, single-metric analysis. Real experiments need
guardrail metrics, segment checks, novelty/primacy effects and
multiple-comparison discipline before shipping on one p-value.

Run: `python ab_test_analysis.py` → `outputs/metrics.json`, `outputs/ab_test_results.png`
