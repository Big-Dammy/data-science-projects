# Customer Segmentation (RFM Clustering)

**Question:** Can an e-commerce customer base be split into a small number of
actionable segments from buying behaviour alone?

**Data:** Synthetic customers (4,200, seed 11) drawn from four unlabelled
behaviour types, described by RFM features: recency (days since last order),
frequency (orders/year) and monetary value (£/year).

**Method:** K-Means implemented in NumPy, log-transformed frequency/monetary
values, standardised features. K explored with the elbow method (k = 2–8);
k = 4 chosen and segments profiled in business terms.

**Results:** Four clean segments recovered —
- **Loyal high spenders** (878): ordered ~19 days ago, 22 orders/year, £1,488/year
- **Regulars** (1,411): 46 days, 9.2 orders, £536/year
- **New / occasional** (1,192): 16 days, 2.4 orders, £155/year
- **Lapsed – win back** (719): 221 days since last order, £255/year

Each maps to a different action: protect/reward, grow basket, onboard to a
second purchase, and win-back offers respectively.

**Limitations:** Synthetic clusters are well separated; real RFM data is
continuous, so segment boundaries are judgement calls. K-Means favours round,
similar-sized clusters and is sensitive to scaling choices.

Run: `python customer_segmentation.py` → `outputs/metrics.json`, `outputs/segments.png`
