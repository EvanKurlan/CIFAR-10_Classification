| Model | Key settings | CV macro-F1 (tuning, mean ± std) | Val accuracy | Val macro-F1 | Val macro precision | Val macro recall | Fit time (s) | Predict time (s) |
|---|---|---|---|---|---|---|---|---|
| Dummy (most frequent) | strategy=most_frequent | — | 0.100 | 0.018 | 0.010 | 0.100 | 0.0 | 0.00 |
| Logistic regression | C=0.001, solver=lbfgs, max_iter=1000 | 0.378 ± 0.008 | 0.418 | 0.414 | 0.413 | 0.418 | 21.1 | 0.10 |
| PCA → kNN | n_components=50, k=11, weights=distance, p=2 | 0.335 ± 0.007 | 0.404 | 0.400 | 0.450 | 0.404 | 3.0 | 0.68 |
| MLP | hidden=(512, 256), alpha=0.1, relu, adam, lr=0.001, batch=256, early_stopping | 0.427 ± 0.012 | 0.503 | 0.500 (seeds 0.509 ± 0.003) | 0.504 | 0.503 | 127.7 | 0.19 |
