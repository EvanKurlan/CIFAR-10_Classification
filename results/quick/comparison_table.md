| Model | Key settings | CV macro-F1 (tuning, mean ± std) | Val accuracy | Val macro-F1 | Val macro precision | Val macro recall | Fit time (s) | Predict time (s) |
|---|---|---|---|---|---|---|---|---|
| Dummy (most frequent) | strategy=most_frequent | — | 0.100 | 0.018 | 0.010 | 0.100 | 0.0 | 0.00 |
| Logistic regression | C=0.001, solver=lbfgs, max_iter=1000 | 0.334 ± 0.010 | 0.385 | 0.382 | 0.382 | 0.385 | 6.2 | 0.14 |
| PCA → kNN | n_components=50, k=11, weights=distance, p=2 | 0.267 ± 0.017 | 0.322 | 0.313 | 0.371 | 0.322 | 0.8 | 0.41 |
| MLP | hidden=(512, 256), alpha=0.01, relu, adam, lr=0.001, batch=256, early_stopping | 0.345 ± 0.001 | 0.413 | 0.413 (seeds 0.415 ± 0.002) | 0.415 | 0.413 | 31.1 | 0.30 |
