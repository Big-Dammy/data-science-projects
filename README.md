# Data Science Projects

Five end-to-end data science projects by **Damilola Eniolorunda**
(MSc Data Science, University of Sunderland), covering classification,
regression, clustering, recommender systems and experimentation. Every model
is implemented from scratch in NumPy (no scikit-learn), every dataset is
synthetic, seeded and labelled as such, and every metric comes from an actual
held-out run — including the unflattering ones, discussed in each project's
limitations.

| # | Project | Technique | Headline result |
|---|---------|-----------|-----------------|
| 01 | [Customer Churn Prediction](01-customer-churn-prediction/) | Logistic regression (gradient descent) | ROC-AUC 0.804, F1 0.623 |
| 02 | [House Price Regression](02-house-price-regression/) | Ridge regression | MAE £20.8k, R² 0.941 |
| 03 | [Customer Segmentation](03-customer-segmentation-clustering/) | K-Means on RFM features | 4 actionable segments, 4,200 customers |
| 04 | [Movie Recommender System](04-movie-recommender-system/) | Matrix factorisation (SGD) | RMSE 0.758 vs 1.270 movie-mean baseline |
| 05 | [A/B Test Analysis](05-ab-test-analysis/) | Two-proportion z-test, power, peeking simulation | +1.66pp lift, p = 0.0003; peeking false positives 20% |

## Running

```bash
pip install -r requirements.txt
python 01-customer-churn-prediction/churn_prediction.py
python 02-house-price-regression/house_price_regression.py
python 03-customer-segmentation-clustering/customer_segmentation.py
python 04-movie-recommender-system/recommender.py
python 05-ab-test-analysis/ab_test_analysis.py
```

Each script regenerates its `outputs/metrics.json` and chart.

## Skills demonstrated

Python (NumPy, pandas, matplotlib) · statistical modelling · classification
and regression evaluation · unsupervised learning · collaborative filtering ·
experiment design and inference · honest reporting of limitations

More work: [data-analysis-portfolio](https://github.com/Big-Dammy/data-analysis-portfolio)
· [software-projects-portfolio](https://github.com/Big-Dammy/software-projects-portfolio)
· [GitHub profile](https://github.com/Big-Dammy)
· [LinkedIn](https://www.linkedin.com/in/damilola-eniolorunda-8140b9183/)

MIT licensed — see [LICENSE](LICENSE).
