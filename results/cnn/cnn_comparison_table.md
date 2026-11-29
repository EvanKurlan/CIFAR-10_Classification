| Model | Trainable params | Val accuracy | Val macro-F1 (seed 0) | Val macro-F1 over seeds | Fit time (s) | Predict time (s) | ECE | Errors with p > 0.8 |
|---|---|---|---|---|---|---|---|---|
| MLP (512, 256) | 1,707,274 | 0.503 | 0.500 | 0.509 ± 0.003 (n=3) | 128 | 0.19 | 0.141 | 14.6% |
| B4: B3 with base width 64 (chosen) | 1,148,874 | 0.906 | 0.906 | 0.909 ± 0.003 (n=3) | 2888 | 3.19 | 0.040 | 43.3% |

**Milestone 2's most confused pairs (validation errors, both directions, seed 0):**

| Pair | MLP | B4 |
|---|---|---|
| cat <-> dog | 348 | 164 |
| automobile <-> truck | 302 | 44 |
| bird <-> deer | 296 | 41 |
| airplane <-> ship | 239 | 39 |
| bird <-> cat | 224 | 35 |

**B4: most confused pairs now:** cat <-> dog (164), cat <-> frog (56), bird <-> frog (47), airplane <-> bird (47), automobile <-> truck (44)
