| Run | Description | Trainable params | Holdout macro-F1 | Val macro-F1 | Val accuracy | Best epoch / epochs | Fit time (s) | s/epoch | ECE (before → after T) | Errors with p > 0.8 |
|---|---|---|---|---|---|---|---|---|---|---|
| MLP (Milestone 2) | hidden=(512, 256), alpha=0.1, relu, adam, lr=0.001, batch=256, early_stopping | 1,707,274 | — | 0.500 | 0.503 | — | 128 | — | 0.141 | 14.6% |
| A | Lecture compact CNN (slide 27) | 20,042 | 0.270 | 0.274 | 0.301 | 3 / 3 | 3 | 1.0 | 0.059 → 0.050 | 0.0% → 0.0% |
| B0 | Plain mini-VGG (no BN, no augmentation, no dropout) | 288,298 | 0.281 | 0.287 | 0.329 | 3 / 3 | 6 | 2.1 | 0.033 → 0.037 | 0.5% → 0.0% |
| B1 | B0 + BatchNorm | 288,746 | 0.286 | 0.307 | 0.348 | 2 / 3 | 6 | 2.1 | 0.061 → 0.016 | 0.6% → 0.1% |
| B2 | B1 + augmentation | 288,746 | 0.219 | 0.254 | 0.315 | 2 / 3 | 7 | 2.3 | 0.131 → 0.034 | 1.1% → 0.0% |
| B3 | B2 + dropout (full model) | 288,746 | 0.284 | 0.299 | 0.349 | 3 / 3 | 7 | 2.4 | 0.172 → 0.027 | 4.6% → 0.1% |
| B4 | B3 with base width 64 | 1,148,874 | 0.277 | 0.306 | 0.356 | 3 / 3 | 18 | 6.1 | 0.314 → 0.020 | 28.5% → 0.4% |
