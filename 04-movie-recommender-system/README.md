# Movie Recommender System

**Question:** Can latent-factor collaborative filtering beat simple
popularity/average baselines at predicting what a user will rate highly?

**Data:** Synthetic ratings (600 users, 400 movies, 45,000 ratings, seed 23)
generated from latent user/movie factors plus user and movie biases, rounded
to a 1–5 star scale. 38,000 ratings train, 7,000 held out.

**Method:** Matrix factorisation (16 latent factors, user/movie biases)
trained by stochastic gradient descent in NumPy with L2 regularisation.
Baselines: global mean and shrunk per-movie mean.

**Results (held-out):** RMSE improves from 1.311 (global mean) and 1.270
(movie mean) to **0.758** with matrix factorisation; MAE 0.574 stars.
Precision@10 is 0.028 — low in absolute terms because held-out "liked"
movies per user are sparse (most top-10 recommendations simply were never
rated in the test window, which counts as a miss), so RMSE is the fairer
headline here.

**Limitations:** Synthetic ratings come from exactly the latent-factor family
being fitted, so the gain over baselines is optimistic versus real data with
position bias, popularity effects and cold-start users/items, none of which
are modelled here.

Run: `python recommender.py` → `outputs/metrics.json`, `outputs/learning_curve.png`
