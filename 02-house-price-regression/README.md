# House Price Regression

**Question:** How accurately can property price be predicted from physical and
location features, and what is each feature worth?

**Data:** Synthetic housing sales (4,000 properties, seed 7) generated from a
known pricing formula plus noise — floor area, bedrooms, bathrooms, age,
distance to centre, garden and energy rating. Median price £338k.

**Method:** Ridge regression in NumPy (closed-form solve, standardised
features), 75/25 train/test split, compared against a predict-the-mean
baseline. Coefficients converted back to £ thousands per unit.

**Results (held-out test set):** MAE £20.8k, RMSE £26.3k, MAPE 7.1%,
R² 0.941, versus £87.3k MAE for the mean baseline. Recovered values are close
to the true generating effects: ~£2.33k per sq metre, +£15.7k for a garden,
−£4.6k per km from the centre, +£6.7k per energy-rating band — a useful
sanity check that the model is learning the right structure.

**Limitations:** Real prices depend on micro-location, condition and market
timing, none of which are in this synthetic set; expect materially worse
error and messier coefficients on real listings. Linear form cannot capture
interactions (e.g. area value differing by neighbourhood).

Run: `python house_price_regression.py` → `outputs/metrics.json`, `outputs/predicted_vs_actual.png`
