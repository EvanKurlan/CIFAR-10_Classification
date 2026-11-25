# CIFAR-10 Classification

Project investigating which CIFAR-10 classes are hardest to distinguish and what contributes to classification errors. It audits the CIFAR-10 Python archive, evaluates a majority-class baseline, and compares three learned models (multinomial logistic regression, PCA → kNN and an MLP) under one evaluation protocol.

## Setup

The workflow expects `cifar-10-python.tar.gz` in the repository root. If it is not present after cloning, download the official CIFAR-10 Python archive:

```powershell
Invoke-WebRequest -Uri https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -OutFile .\cifar-10-python.tar.gz
```

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## How to run the project

From the repository root:

```powershell
python .\src\cifar_baseline.py
```

The script prints the data audit and baseline metrics, and writes the complete results to `results/baseline_results.json`. To use another copy of the archive:

```powershell
python .\src\cifar_baseline.py --archive C:\path\to\cifar-10-python.tar.gz --output results\baseline_results.json
```

### Milestone 2 model comparison

```powershell
# Smoke test (a few minutes): tunes on 2,000 images, fits on 5,000; writes to results\quick and figures\quick
python .\src\run_experiments.py --quick

# Full run: tunes on 10,000 images (3-fold CV), fits on 40,000, evaluates on the 10,000 validation images
python .\src\run_experiments.py

# Re-fit/evaluate without re-tuning, or a subset of models
python .\src\run_experiments.py --skip-tuning --models m1 m3

# Re-draw figures from saved results (no training)
python .\src\make_figures.py

# MLP architecture sensitivity analysis: depth, width and layer shape (about 22 min; never uses the test set)
python .\src\architecture_sweep.py

# ONE-TIME final evaluation of the chosen model on the official test set (run last, once)
python .\src\run_experiments.py --final-test --model m3
```

Outputs:

- `results/tuning_results.json`: grid-search results for each model
- `results/comparison_results.json`: validation metrics, diagnostics and error analysis
- `results/comparison_table.md`: the results table
- `results/mlp_seed_runs.json`: MLP repeated with 3 random seeds
- `results/predictions_val.npz`: validation predictions and probabilities
- `results/final_test_result.json`: the one-time test-set result
- `results/run_log.txt`: console log of the full run
- `results/architecture_sweep.json`, `results/architecture_sweep_table.md`: the architecture sweep
- `figures/`: confusion matrices, per-class F1, MLP learning curve, logistic-regression weight templates and misclassified examples

### Milestone 3 CNN (Plan B: small VGG-style CNN)

The CNN code is in `src/cnn/` and uses Keras 3 on the PyTorch backend. On native Windows, this is how Keras can use an NVIDIA GPU. Install the extra dependencies into the same virtual environment:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-cnn.txt
```

```powershell
python .\src\cnn\check_gpu.py                                   # confirm the GPU is used; GPU vs CPU seconds per epoch
python .\src\cnn\run_cnn.py --check-data                        # figure checking the image reshape and augmentation
python .\src\cnn\run_cnn.py --quick                             # smoke test: 5k images, 3 epochs -> results\cnn\quick
python .\src\cnn\run_cnn.py                                     # ablation ladder: A, B0-B4, seed 0
python .\src\cnn\run_cnn.py --select                            # pre-registered selection rule (early-stop holdout)
python .\src\cnn\run_cnn.py --experiments selected --seeds 1 2  # repeat the chosen variant with seeds 1 and 2
python .\src\cnn\run_cnn.py --final-test                        # ONE-TIME test evaluation of the chosen variant
```

Models train on 36,000 images. Early stopping and model selection use a 4,000-image holdout taken from the 40,000 Milestone 2 training images. Every model is scored on the same 10,000 validation images as Milestone 2. Outputs go to `results/cnn/` (`cnn_results.json`, `cnn_ablation_table.md`, `cnn_comparison_table.md`, `predictions_val.npz`, `run_log.txt`) and `figures/cnn/`. Model weights are saved to `results/cnn/models/`, which is git-ignored. All hyperparameters and the reasons for them are listed in [milestoneDetails/cnn_plan_B_hyperparameters.md](milestoneDetails/cnn_plan_B_hyperparameters.md).

## Project notes

- [milestoneDetails/milestone2.md](milestoneDetails/milestone2.md): data audit, split design, model comparison, error analysis and draft conclusion.
- [requirements.txt](requirements.txt): the Python dependencies.
- `src/cifar_baseline.py`: loading, audit and majority-class baseline.
- `src/data.py`, `src/models.py`, `src/evaluate.py`: the shared split, the model pipelines with their tuning grids, and the metrics.
- `src/run_experiments.py`, `src/make_figures.py`: the experiment entry point and the figure generation.
- `src/architecture_sweep.py`: the MLP depth, width and shape sensitivity analysis.

Dataset source: Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton, University of Toronto, [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html). 

## Assistance declaration

Generative AI assistance was used to create the initial project scaffold, README and analysis code. In Milestone 3, it was used to create the code of the models, the results, and visuals for each model. All critical decisions, like which models, loss functions, and output functions to use were made by me. Advanced prompting was used to achieve these specific outcomes. All numbers come from the project's scripts.
