| Run | Description | Trainable params | Holdout macro-F1 | Val macro-F1 | Val accuracy | Best epoch / epochs | Fit time (s) | s/epoch | ECE (before → after T) | Errors with p > 0.8 |
|---|---|---|---|---|---|---|---|---|---|---|
| MLP (Milestone 2) | hidden=(512, 256), alpha=0.1, relu, adam, lr=0.001, batch=256, early_stopping | 1,707,274 | — | 0.500 | 0.503 | — | 128 | — | 0.141 | 14.6% |
| A | Lecture compact CNN (slide 27) | 20,042 | 0.656 | 0.663 | 0.664 | 90 / 100 | 406 | 4.1 | 0.015 → 0.020 | 8.1% → 7.2% |
| B0 | Plain mini-VGG (no BN, no augmentation, no dropout) | 288,298 | 0.786 | 0.795 | 0.794 | 25 / 40 | 355 | 8.9 | 0.156 → 0.011 | 70.7% → 15.1% |
| B1 | B0 + BatchNorm | 288,746 | 0.799 | 0.802 | 0.802 | 36 / 51 | 725 | 14.2 | 0.123 → 0.008 | 54.0% → 15.5% |
| B2 | B1 + augmentation | 288,746 | 0.875 | 0.874 | 0.875 | 50 / 65 | 998 | 15.3 | 0.045 → 0.010 | 35.9% → 17.9% |
| B3 | B2 + dropout (full model) | 288,746 | 0.868 | 0.878 | 0.879 | 72 / 87 | 1468 | 16.9 | 0.024 → 0.008 | 29.1% → 18.0% |
| B4 | B3 with base width 64 | 1,148,874 | 0.904 | 0.906 | 0.906 | 75 / 90 | 2888 | 32.1 | 0.040 → 0.007 | 43.3% → 21.0% |
