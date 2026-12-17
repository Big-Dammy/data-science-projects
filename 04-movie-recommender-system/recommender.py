"""Movie recommender: matrix factorisation (SGD) implemented in NumPy.

Synthetic (seeded) ratings generated from latent user/movie factors plus
biases, so recommendation quality can be measured against held-out ratings
and compared with simple baselines.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(23)
OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

n_users, n_movies, true_factors = 600, 400, 8
user_factors = rng.normal(0, 0.7, (n_users, true_factors))
movie_factors = rng.normal(0, 0.7, (n_movies, true_factors))
user_bias = rng.normal(0, 0.35, n_users)
movie_bias = rng.normal(0, 0.45, n_movies)

n_ratings = 45000
users = rng.integers(0, n_users, n_ratings)
movies = rng.integers(0, n_movies, n_ratings)
true_score = (3.4 + user_bias[users] + movie_bias[movies]
              + np.einsum("ij,ij->i", user_factors[users], movie_factors[movies]))
ratings = np.clip(np.round(true_score + rng.normal(0, 0.55, n_ratings)), 1, 5)

idx = rng.permutation(n_ratings)
train, test = idx[:38000], idx[38000:]

# --- Baselines ---------------------------------------------------------------
global_mean = ratings[train].mean()
rmse_mean = float(np.sqrt(np.mean((ratings[test] - global_mean) ** 2)))
movie_mean = np.full(n_movies, global_mean)
for m in range(n_movies):
    seen = ratings[train][movies[train] == m]
    if len(seen): movie_mean[m] = (seen.sum() + 10 * global_mean) / (len(seen) + 10)
rmse_movie = float(np.sqrt(np.mean((ratings[test] - movie_mean[movies[test]]) ** 2)))

# --- Matrix factorisation by SGD ---------------------------------------------
K, lr, reg, epochs = 16, 0.02, 0.02, 40
P = rng.normal(0, 0.1, (n_users, K)); Q = rng.normal(0, 0.1, (n_movies, K))
bu = np.zeros(n_users); bm = np.zeros(n_movies); mu = global_mean
history = []
for epoch in range(epochs):
    order = rng.permutation(train)
    for i in order:
        u, m, r = users[i], movies[i], ratings[i]
        err = r - (mu + bu[u] + bm[m] + P[u] @ Q[m])
        bu[u] += lr * (err - reg * bu[u]); bm[m] += lr * (err - reg * bm[m])
        pu = P[u].copy()
        P[u] += lr * (err * Q[m] - reg * P[u])
        Q[m] += lr * (err * pu - reg * Q[m])
    pred_test = mu + bu[users[test]] + bm[movies[test]] + np.einsum(
        "ij,ij->i", P[users[test]], Q[movies[test]])
    history.append(float(np.sqrt(np.mean((ratings[test] - pred_test) ** 2))))

rmse_mf = history[-1]
mae_mf = float(np.mean(np.abs(ratings[test] - np.clip(pred_test, 1, 5))))

# Precision@10: of the top-10 recommended unseen movies, share the user
# actually rated >=4 in the held-out set (only users with held-out likes)
hits, counted = 0, 0
test_likes = {}
for i in test:
    if ratings[i] >= 4:
        test_likes.setdefault(users[i], set()).add(movies[i])
seen_by_user = {}
for i in train:
    seen_by_user.setdefault(users[i], set()).add(movies[i])
for u, liked in test_likes.items():
    scores = mu + bu[u] + bm + Q @ P[u]
    scores[list(seen_by_user.get(u, []))] = -np.inf
    top10 = np.argsort(scores)[-10:]
    hits += len(set(top10) & liked); counted += 1
precision_at_10 = hits / max(counted * 10, 1)

metrics = {
    "dataset": "synthetic movie ratings (seed 23)",
    "users": n_users, "movies": n_movies, "ratings": n_ratings,
    "rmse_global_mean_baseline": round(rmse_mean, 4),
    "rmse_movie_mean_baseline": round(rmse_movie, 4),
    "rmse_matrix_factorisation": round(rmse_mf, 4),
    "mae_matrix_factorisation": round(mae_mf, 4),
    "precision_at_10": round(float(precision_at_10), 4),
    "users_evaluated_for_precision": counted,
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))

plt.figure(figsize=(7, 4))
plt.plot(range(1, epochs + 1), history, color="#2563eb")
plt.axhline(rmse_movie, color="grey", ls="--", label="Movie-mean baseline")
plt.xlabel("Epoch"); plt.ylabel("Held-out RMSE")
plt.title("Matrix factorisation learning curve (synthetic ratings)")
plt.legend(); plt.tight_layout()
plt.savefig(OUT / "learning_curve.png", dpi=150); plt.close()
