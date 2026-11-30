# CIFAR-10 Classification

Project investigating which CIFAR-10 classes are hardest to distinguish and what contributes to classification errors. It audits the CIFAR-10 Python archive, evaluates a majority-class baseline, compares three pixel flattened learned models (multinomial logistic regression, PCA → kNN and an MLP) and a ladder of five convolutional networks. Comparing them shows what errors go away as the models improve and which persist.

## Headline findings

The final CNN reached a macro-F1 of 0.913 on the test set, compared with 0.513 for the MLP. On the shared validation set, the majority-class baseline scored 0.018, logistic regression 0.414, PCA → kNN 0.400, the MLP 0.500 and the final CNN 0.906.

Cat is the hardest class for every model, and cat ↔ dog is the most persistent confusion. Between the MLP and the final CNN, cat ↔ dog errors only halve, from 348 to 164 on the validation set, and the final CNN still recognises only 78% of test cats.

The flattened-pixel models mostly confuse classes that share backgrounds rather than classes with similar objects. For example, kNN labels 23% of cats as frog and 23% of horses as deer, and all three of these models stall at 0.40–0.50 macro-F1. Convolution removes most of these background-driven errors: airplane ↔ ship confusions fall from 239 to 39 and bird ↔ deer from 296 to 41.

What remains for the final CNN is fine-grained animal confusion and genuinely ambiguous images. Animal ↔ animal mistakes make up 68% of its errors, and about half of its errors fall on 490 images that all three training seeds got wrong. Of the CNN components tested, augmentation gave the largest gain at +0.07 macro-F1. BatchNorm and dropout mainly made the model's confidence more reliable rather than raising its score.


## Setup

The workflow expects `cifar-10-python.tar.gz` in the repository root. If it isn't present after cloning, download the official archive:

```powershell
Invoke-WebRequest -Uri https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -OutFile .\cifar-10-python.tar.gz
```

Create the environment:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The CNNs use Keras 3 on the PyTorch backend, which is how Keras can use an NVIDIA GPU on native Windows. Install the extra dependencies into the same environment:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-cnn.txt
```

## How to run

All commands run from the repository root.

**Data audit and baseline**

```powershell
python .\src\cifar_baseline.py
```

**Flattened-pixel models (logistic regression, PCA → kNN, MLP)**

```powershell
python .\src\run_experiments.py --quick            # smoke test (a few minutes)
python .\src\run_experiments.py                    # full run: tune with 3-fold CV, fit on 40k, score on validation
python .\src\make_figures.py                       # redraw figures from saved results
python .\src\architecture_sweep.py                 # MLP depth/width sensitivity analysis (~22 min, no test set)
python .\src\run_experiments.py --final-test --model m3   # ONE-TIME test evaluation
```

**CNNs**

```powershell
python .\src\cnn\check_gpu.py                                   # confirm the GPU is used; seconds per epoch
python .\src\cnn\run_cnn.py --check-data                        # figure checking the reshape and augmentation
python .\src\cnn\run_cnn.py --quick                             # smoke test: 5k images, 3 epochs
python .\src\cnn\run_cnn.py                                     # ablation ladder B0-B4, seed 0
python .\src\cnn\run_cnn.py --select                            # apply the selection rule
python .\src\cnn\run_cnn.py --experiments selected --seeds 1 2  # repeat the chosen variant with two more seeds
python .\src\cnn\run_cnn.py --final-test                        # ONE-TIME test evaluation
```

**Whole-project comparison figures (no training)**

```powershell
python .\src\project_figures.py
```

The full CNN ladder plus seed repeats takes about 3–4 hours on a GTX 1650 (4 GB). Smoke-test outputs go to `quick/` subfolders, which are git-ignored.
```
## Repository structure

```
.
├── cifar-10-python.tar.gz        dataset archive (git-ignored, download separately)
├── requirements.txt              core dependencies
├── requirements-cnn.txt          extra CNN dependencies (Keras 3; torch installed separately)
├── src/
│   ├── cifar_baseline.py         loading, data audit, majority-class baseline
│   ├── data.py                   the shared train/validation split
│   ├── models.py                 flattened-pixel model pipelines and tuning grids
│   ├── evaluate.py               metrics and error analysis
│   ├── run_experiments.py        entry point for the flattened-pixel models
│   ├── make_figures.py           figures for the flattened-pixel models
│   ├── architecture_sweep.py     MLP architecture sensitivity analysis
│   ├── project_figures.py        cross-model comparison figures
│   └── cnn/
│       ├── cnn_common.py         Keras backend, paths, training settings, logging
│       ├── cnn_data.py           image reshaping and fit/holdout/validation split
│       ├── cnn_models.py         mini-VGG builder, augmentation, the B0–B4 ladder
│       ├── cnn_train.py          compile, callbacks, training loop
│       ├── cnn_eval.py           metrics, calibration (ECE, temperature scaling), error pairs
│       ├── cnn_figures.py        CNN tables and figures
│       ├── run_cnn.py            CNN entry point (ladder, selection, seeds, final test)
│       └── check_gpu.py          GPU check and timing
├── results/
│   ├── *.json, *.md, *.npz       flattened-pixel results, tables, predictions, test result
│   └── cnn/                      CNN results, tables, predictions, run log
│       └── models/               saved CNN weights (git-ignored)
└── figures/
    ├── *.png                     flattened-pixel model figures
    ├── cnn/                      CNN figures (ablation, learning curves, confusion matrix, filters, errors)
    └── project/                  whole-project comparison figures
```

### Running the CNN models

The CNN code is in `src/cnn/` and uses Keras 3 on the PyTorch backend. On native Windows, this is how Keras can use an NVIDIA GPU. Install the extra dependencies into the same virtual environment:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-cnn.txt
```

```powershell
python .\src\cnn\check_gpu.py                                   # confirm the GPU is used; GPU seconds per epoch
python .\src\cnn\run_cnn.py --check-data                        # figure checking the image reshape and augmentation
python .\src\cnn\run_cnn.py --quick                             # smoke test: 5k images, 3 epochs -> results\cnn\quick
python .\src\cnn\run_cnn.py                                     # ablation ladder: B0-B4, seed 0
python .\src\cnn\run_cnn.py --select                            # pre-registered selection rule (early-stop holdout)
python .\src\cnn\run_cnn.py --experiments selected --seeds 1 2  # repeat the chosen variant with seeds 1 and 2
python .\src\cnn\run_cnn.py --final-test                        # ONE-TIME test evaluation of the chosen variant
```

Models train on 36,000 images. Early stopping and model selection use a 4,000-image holdout taken from the 40,000 Milestone 2 training images. Every model is scored on the same 10,000 validation images as Milestone 2. Outputs go to `results/cnn/` (`cnn_results.json`, `cnn_ablation_table.md`, `cnn_comparison_table.md`, `predictions_val.npz`, `run_log.txt`) and `figures/cnn/`. Model weights are saved to `results/cnn/models/`, which is git-ignored. 


Dataset source: Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton, University of Toronto, [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html). 

## Assistance declaration

Generative AI assistance was used to create the README, the code of the models, the resulting outputs, and visuals for each model. All critical decisions, like which models, loss functions, and output functions to use were made by me. Advanced prompting was used to achieve these specific outcomes. All numbers come from the project's scripts.
