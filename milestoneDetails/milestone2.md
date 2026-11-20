# Milestone 2: CIFAR-10 Model Comparison

**Question:** Which CIFAR-10 classes are hardest to distinguish, and what contributes to the classification errors?

## Data Audit

- **Shape and types:** 60,000 images; each is stored as 3,072 `uint8` values (RGB, 32×32×3). Targets are `int64` categorical class IDs (0–9).
- **Data quality:** No missing image values or targets, invalid labels, or exact duplicate images were found.
- **Target distribution:** Balanced across all 10 classes, with 6,000 images per class.
- **Outliers:** Pixel values span 0–255, the expected `uint8` range; none fall outside it. No obvious out-of-range values were found.

## Training - Testing Split

- **Preprocessing:** Read and concatenate the five official training batches. Flatten each image to 3,072 values and rescale to `float32` in [0, 1]; this is a fixed division by 255, so nothing is learned from the data. Any learned preprocessing (`StandardScaler`, `PCA`) sits inside a scikit-learn `Pipeline`, so it is fitted only on the data each model is trained on. No augmentation is used. The majority-class dummy model does not use image features.
- **Split design:** Use the official 50,000-image training set for an 80/20 stratified holdout (40,000 training, 10,000 validation; random seed 42). Every model in this milestone is scored on these **same 10,000 validation images**, the same indices as the Milestone 1 baseline. The official 10,000-image test set was locked during development. It was opened **once**, for the single chosen model, after the comparison and model choice were fixed (see the conclusion).
- **Tuning:** Hyperparameters were chosen only from the 40,000 training images. A fixed stratified subsample of 10,000 training images (seed 42) was searched with `GridSearchCV`, using 3-fold `StratifiedKFold` and macro-F1 scoring. Each model was then refitted with its best settings on all 40,000 training images and evaluated once on the validation set.

## How to Reproduce

From the repository root, with the virtual environment from the README activated:

```powershell
python .\src\run_experiments.py                         # tune + fit + evaluate + figures (≈17 min on a 12-core CPU)
python .\src\run_experiments.py --final-test --model m3 # one-time test-set evaluation (≈4 min)
python .\src\architecture_sweep.py                      # MLP architecture sensitivity analysis (≈22 min; no test set)
```

`--quick` runs a 3-minute smoke test on subsamples (written to `results/quick`, `figures/quick`). `--skip-tuning` reuses the saved grid-search results. All numbers below come from `results/comparison_results.json`, `results/tuning_results.json`, `results/mlp_seed_runs.json` and `results/final_test_result.json`. The console output of the full run is in `results/run_log.txt`.

## Model Comparison

All rows use the same protocol: train on the same 40,000 images and evaluate on the same 10,000 validation images. The CV column comes from tuning on the 10,000-image subsample (mean ± std over 3 folds). The primary metric is **macro-F1**. Classes are balanced, so accuracy and macro recall are equal.

| Model | Key settings | CV macro-F1 (tuning) | Val accuracy | Val macro-F1 | Val macro precision | Val macro recall | Fit time (s) | Predict time (s) |
|---|---|---|---|---|---|---|---|---|
| Dummy (most frequent) | strategy=most_frequent | — | 0.100 | 0.018 | 0.010 | 0.100 | 0.0 | 0.00 |
| Logistic regression | C=0.001, lbfgs, max_iter=1000 | 0.378 ± 0.008 | 0.418 | 0.414 | 0.413 | 0.418 | 21.1 | 0.10 |
| PCA → kNN | 50 components, k=11, distance weights, Euclidean | 0.335 ± 0.007 | 0.404 | 0.400 | 0.450 | 0.404 | 3.0 | 0.68 |
| **MLP** | hidden=(512, 256), alpha=0.1, ReLU, Adam, early stopping | 0.427 ± 0.012 | **0.503** | **0.500** | 0.504 | 0.503 | 127.7 | 0.19 |

**MLP seed variability:** refitting the chosen MLP configuration with seeds 0, 1 and 2 gave a validation macro-F1 of 0.511, 0.508 and 0.507 (**0.509 ± 0.003**). The ranking does not depend on the seed.

The validation scores are higher than the CV scores for every learned model. That is expected, because the final fits use 4× more training images than each tuning fold (40,000 against about 6,700).

## Model Settings and Tuning

| Model | Pipeline | Grid searched | Chosen | Why these hyperparameters matter |
|---|---|---|---|---|
| Logistic regression | `StandardScaler` → `LogisticRegression` (multinomial, i.e. softmax + cross-entropy) | C ∈ {0.0001, 0.001, 0.01, 0.1, 1} | C = 0.001 | C is the inverse L2 regularisation strength. With 3,072 correlated pixel features, weak regularisation overfits: CV macro-F1 fell steadily from 0.378 (C=0.001) to 0.265 (C=1). The C=1 configuration also hit the 1,000-iteration limit during tuning. The final fit converged in 161 iterations. |
| PCA → kNN | `StandardScaler` → `PCA` → `KNeighborsClassifier` | components ∈ {50, 100, 200}; k ∈ {1, 5, 11, 21}; weights ∈ {uniform, distance}; Euclidean | 50 components (83.8% of variance), k = 11, distance weights | PCA reduces 3,072 dimensions to a space where distances are more meaningful and cheaper to compute. Fewer components did better, which suggests the low-variance directions are mostly noise for kNN. k controls smoothing, and distance weighting lets closer neighbours count more. Only Euclidean distance was searched, to limit cost. |
| MLP | `StandardScaler` → `MLPClassifier` (softmax output, cross-entropy loss, ReLU, Adam with lr 0.001, batch 256, early stopping on 10% of training data with patience 10) | hidden ∈ {(256,), (512, 256)}; alpha ∈ {0.0001, 0.001, 0.01, 0.1} | (512, 256), alpha = 0.1 | The hidden sizes set capacity: the two-layer network beat the one-layer network for every alpha. Alpha is the L2 penalty. For (512, 256), alpha 0.001–0.1 performed almost identically (0.426–0.427), so the choice of alpha matters little in that range. The final model has 1.71 million parameters. |

**Changes made during tuning.** The planned grids were C ∈ {0.001…1} and alpha ∈ {0.0001…0.01}. A preliminary smoke run picked values on the edge of both grids, so each was extended by one step before the full run. In the full run, C=0.001 is now an interior optimum. Alpha=0.1 and 50 PCA components are still at the edge of their grids, which is noted under limitations.

### MLP Architecture Sensitivity Analysis

The main grid compared only two architectures, so a follow-up sweep (`src/architecture_sweep.py`) tested the three architecture decisions separately: **number of hidden layers**, **units per layer** and **layer shape** (narrowing "funnel" vs constant width). Every other setting matched the chosen MLP (alpha = 0.1, ReLU, Adam, batch 256, early stopping, seed 42). Each architecture was scored by 3-fold CV on the 10,000-image tuning subsample, then fitted on all 40,000 training images and scored on the same 10,000 validation images. The test set was not used.

**Decision rule, fixed before running:** the test set had already been opened once for `(512, 256)`, so this sweep does **not** change the reported final model. Any better architecture is reported as a next step.

| Hidden layers | Tests | Parameters | CV macro-F1 (10k, 3-fold) | Val macro-F1 (40k fit) | Val accuracy | Best epoch / epochs run |
|---|---|---|---|---|---|---|
| (256,) | 1 layer, narrow | 789,258 | 0.407 ± 0.013 | 0.502 | 0.504 | 16 / 27 |
| (512,) | 1 layer, medium | 1,578,506 | 0.412 ± 0.003 | 0.515 | 0.520 | 11 / 22 |
| (1024,) | 1 layer, wide | 3,157,002 | 0.396 ± 0.003 | 0.512 | 0.511 | 11 / 22 |
| **(512, 256)** | 2 layers, funnel (**chosen model**) | 1,707,274 | **0.427 ± 0.012** | 0.503 | 0.506 | 19 / 30 |
| (512, 512) | 2 layers, constant width | 1,841,162 | **0.427 ± 0.010** | **0.527** | **0.524** | 15 / 26 |
| (1024, 512) | 2 layers, wide funnel | 3,676,682 | 0.423 ± 0.005 | 0.522 | 0.520 | 18 / 29 |
| (512, 256, 128) | 3 layers, funnel | 1,738,890 | 0.418 ± 0.010 | 0.508 | 0.509 | 9 / 20 |

![MLP architecture sweep](../figures/mlp_architecture_sweep.png)

**Noise level.** Each architecture was trained once, so small differences need care. Across this sweep, the main run and the three seed repeats, `(512, 256)` has scored between **0.500 and 0.511** validation macro-F1. Two runs with the same seed can differ slightly (0.500 vs 0.503) because CPU math-library threading isn't bit-for-bit deterministic. Differences under about 0.01 should therefore be treated as noise.

**Findings for each decision:**
- **Number of hidden layers:** two layers are the best depth in CV. All three two-layer models (0.423–0.427) beat every one-layer model (0.396–0.412). A **third layer did not help**: CV fell to 0.418, and its validation score (0.508) matches the two-layer funnel it extends. It also reached its best epoch earliest (epoch 9), which suggests the deeper network is harder to train with these settings. *Two hidden layers is supported.*
- **Units per layer:** wider is not better beyond about 512 units. With one layer, 1,024 units scored worse than 512 in CV (0.396 vs 0.412) and no better on validation (0.512 vs 0.515), with twice the parameters. With two layers, `(1024, 512)` didn't beat `(512, 512)` (CV 0.423 vs 0.427; validation 0.522 vs 0.527), again with twice the parameters. This fits the learning curve: the network already overfits, so capacity isn't the bottleneck. *A first-layer width of 512 is supported.*
- **Layer shape (funnel vs constant width):** halving the second layer is **not supported**. `(512, 512)` tied `(512, 256)` in CV (0.427 vs 0.427) and scored **0.024 higher on validation** (0.527 vs 0.503). That is above the 0.500–0.511 range seen for `(512, 256)`, but `(512, 512)` was trained only once, so it needs repeated seeds before it can be called better. A 256-unit second layer may slightly bottleneck the representation passed to the softmax.
- **CV and validation sometimes disagree.** One-layer models ranked lower in CV on 10,000 images but caught up when fitted on 40,000. Rankings from a small tuning subsample don't fully carry over to the full training set, which is a limitation of the tuning protocol.

**Overall:** every architecture tested lies within about 0.025 macro-F1 of the others on validation. The gap between the MLP and logistic regression is 0.086. Architecture is a second-order choice for this problem, and the flattened-pixel representation matters more. The evidence supports two hidden layers of about 512 units. The funnel shape is not justified, and `(512, 512)` is the recommended configuration to confirm with repeated seeds next.

## Visualisations

**Figure 1: MLP confusion matrix (validation, row-normalised so the diagonal is recall).**

![MLP confusion matrix](../figures/confusion_matrix_best.png)

Most errors fall into a few blocks: cat/dog, automobile/truck, the animal classes bird/deer/frog, and airplane/ship.

**Figure 2: Per-class F1 for each model.**

![Per-class F1](../figures/per_class_f1.png)

The MLP is best on all 10 classes. Cat, dog, bird and deer are the four hardest classes for all three models. Ship and the vehicles are the easiest.

**Figure 3: MLP learning curve.**

![MLP learning curve](../figures/mlp_learning_curve.png)

Training loss keeps falling, from 2.04 to 0.81. The early-stopping validation accuracy peaks at epoch 10 (0.512) and then levels off. Training stopped at epoch 21 and the best weights were kept. This is the overfitting pattern from Week 9: the network goes on fitting the training set without generalising better.

Additional figures are in `figures/`: confusion matrices for all three models (`confusion_matrices_all.png`), logistic-regression weight templates (`logreg_weight_templates.png`) and misclassified examples (`misclassified_examples.png`).

## Error Analysis

**Hardest classes.** For the MLP, the hardest classes are **cat** (F1 0.32, recall 0.31), **dog** (F1 0.37, recall 0.31) and **bird** (F1 0.42). The easiest are **ship** (0.62), **automobile** (0.60) and **horse** (0.58). Cat is also the hardest class for logistic regression (F1 0.29) and kNN (0.25). The difficulty is in the data and the pixel representation, not one particular model.

**Most frequent confusions (MLP, validation).** Counting errors in both directions, the most confused pairs are:

| Pair | Errors (both directions) |
|---|---|
| cat ↔ dog | 348 |
| automobile ↔ truck | 302 |
| bird ↔ deer | 296 |
| airplane ↔ ship | 239 |
| bird ↔ cat | 224 |

The single largest error type is *dog predicted as cat*, at 204 images, or 20.4% of all dogs. *Truck → automobile* (167) and *deer → bird* (182) follow. Logistic regression shares two of the MLP's top five error types (cat → dog and truck → automobile).

**What drives the errors.**
- **Similar shape and texture at 32×32:** cats and dogs, and automobiles and trucks, look alike at this resolution. Their pixel vectors overlap heavily, so all three models struggle with these pairs.
- **Background colour:** this is the clearest pattern in the simpler models. kNN rarely predicts the vehicle classes: automobile recall is 0.31 and truck recall 0.33, although its precision on them is high (0.66 and 0.62). Meanwhile it predicts *frog* and *deer* far too often, with precision of only 0.32 and 0.27. Its largest errors are cat → frog (23% of cats), horse → deer (23%) and dog → frog (22%). Nearest neighbours in PCA space tend to share overall colour and background, such as green or brown natural scenes, rather than the object. The logistic-regression weight templates (`logreg_weight_templates.png`) show the same thing: ship has a blue lower half (water), frog and deer have green or brown centres and borders, and airplane and ship are confused with each other in both directions (162 and 164 images), which fits their shared blue backgrounds.
- **No spatial invariance:** all three models see a flat vector of pixels. A cat shifted a few pixels to the side is a completely different input. This limits every model here, and is the main reason the scores level off around 0.50.
- **Overconfidence:** the MLP's mean top softmax probability is 0.73 on correct predictions but still 0.56 on wrong ones, and 14.6% of its errors have a probability above 0.8. For logistic regression the figure is 0.9%. The MLP's probabilities are noticeably overconfident (Week 9: softmax ≠ calibration), so they shouldn't be used as reliable confidence scores without calibration.

## Conclusion (Draft)

**Current best model:** the **MLP**: two hidden layers (512 and 256 ReLU units), softmax output, cross-entropy loss, L2 alpha = 0.1, Adam and early stopping.

**Evidence:**
- **Validation:** macro-F1 0.500 and accuracy 0.503 on the shared 10,000 validation images.
- **Against the other models:** +0.086 macro-F1 over logistic regression (0.414), +0.100 over PCA → kNN (0.400) and +0.482 over the dummy baseline (0.018).
- **Stability:** the result held across random seeds (0.509 ± 0.003), and the MLP was best on every class.
- **What the gap shows:** logistic regression is the same softmax and cross-entropy model without hidden layers, so the 0.086 gap is the value of the learned nonlinear features.
- **One-time test result:** refitted on all 50,000 training images, the MLP scored **0.514 accuracy and 0.513 macro-F1** on the official test set (`results/final_test_result.json`). This is consistent with validation. The top test confusions are the same as on validation: dog → cat (247), automobile → truck (180) and cat → dog (158).
- **Cost:** the MLP takes about 2 minutes to train, against 21 s for logistic regression and 3 s for kNN. All three predict in under a second.

**Limitations:**
- Tuning used a 10,000-image subsample and 3-fold CV, and the final comparison uses a single validation holdout rather than repeated CV.
- The grids were small, and two chosen values (alpha = 0.1 and 50 PCA components) sit at the edge of their grids, so better settings may lie outside them.
- Flattened pixels discard spatial structure, so all models are sensitive to object position and background colour.
- The MLP's probabilities are overconfident, and its learning curve shows overfitting after about epoch 10.
- The architecture sweep found that the chosen funnel shape `(512, 256)` is not the best tested. `(512, 512)` tied it in CV and scored higher on validation (0.527 vs 0.503, one seed). The final model was kept because the test set had already been used, so the reported test score is probably slightly pessimistic for this model family.
- MLP training on CPU is not bit-for-bit reproducible across thread settings: the same seed gave 0.500 and 0.503.
- Results are on CIFAR-10's 32×32 images and may not transfer to other image sizes or domains.

**Next steps:**
1. Try a convolutional neural network, which shares weights across positions and learns local edge and texture features. It directly targets the position and background problems found above.
2. Add data augmentation (random crops and horizontal flips).
3. Confirm `(512, 512)` with repeated seeds and repeated CV. Adopt it for the next milestone if the gain over `(512, 256)` holds.
4. Extend the grids past the current edges (larger alpha, fewer PCA components), and add `HistGradientBoostingClassifier` on PCA features as a boosted-tree comparison (suggested in Week 9).
5. Check and, if needed, calibrate the MLP's probabilities.
6. Evaluate per-class performance with repeated stratified CV to put confidence intervals on the hardest-class findings.

## Repository and Assistance Declaration

**Repository:** `<REPOSITORY URL — to be filled in by student>`

**Assistance declaration (draft — review and edit before submission):** Generative AI (Claude, Anthropic) was used to scaffold the initial project and README. In Milestone 2 it was also used to review the lecture material for suitable methods, draft the implementation plan (`MILESTONE2_PLAN.md`), write the experiment code (`src/data.py`, `src/models.py`, `src/evaluate.py`, `src/run_experiments.py`, `src/make_figures.py`, `src/architecture_sweep.py`) and draft this write-up from the generated results. All reported numbers come from the scripts in this repository. *[Student: describe your own review, checks and changes here.]*
