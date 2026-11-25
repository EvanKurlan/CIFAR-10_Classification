_Provisional: --select has not been run yet._

| Model | Trainable params | Val accuracy | Val macro-F1 (seed 0) | Val macro-F1 over seeds | Fit time (s) | Predict time (s) | ECE | Errors with p > 0.8 |
|---|---|---|---|---|---|---|---|---|
| MLP (512, 256) | 1,707,274 | 0.503 | 0.500 | 0.509 ± 0.003 (n=3) | 128 | 0.19 | 0.141 | 14.6% |
| A: Lecture compact CNN (slide 27) | 20,042 | 0.301 | 0.274 | — | 3 | 0.38 | 0.059 | 0.0% |
| B0: Plain mini-VGG (no BN, no augmentation, no dropout) (chosen) | 288,298 | 0.329 | 0.287 | — | 6 | 1.01 | 0.033 | 0.5% |

**Milestone 2's most confused pairs (validation errors, both directions, seed 0):**

| Pair | MLP | A | B0 |
|---|---|---|---|
| cat <-> dog | 348 | 377 | 454 |
| automobile <-> truck | 302 | 368 | 471 |
| bird <-> deer | 296 | 147 | 51 |
| airplane <-> ship | 239 | 498 | 478 |
| bird <-> cat | 224 | 187 | 143 |

**B0: most confused pairs now:** airplane <-> ship (478), automobile <-> truck (471), cat <-> dog (454), deer <-> frog (451), horse <-> truck (359)
