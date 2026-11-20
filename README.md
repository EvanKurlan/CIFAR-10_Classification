# CIFAR-10 Classification

Project investigating which CIFAR-10 classes are hardest to distinguish and what contributes to classification errors. It audits the CIFAR-10 Python archive, evaluates a majority-class baseline, and compares three learned models (multinomial logistic regression, PCA → kNN and an MLP) under one evaluation protocol. The Milestone 2 write-up is in [milestoneDetails/milestone2.md](milestoneDetails/milestone2.md).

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

## Project notes

- [milestoneDetails/milestone2.md](milestoneDetails/milestone2.md): data audit, split design, model comparison, error analysis and draft conclusion.
- [MILESTONE2_PLAN.md](MILESTONE2_PLAN.md): the implementation plan the code follows.
- [requirements.txt](requirements.txt): the Python dependencies.
- `src/cifar_baseline.py`: loading, audit and majority-class baseline.
- `src/data.py`, `src/models.py`, `src/evaluate.py`: the shared split, the model pipelines with their tuning grids, and the metrics.
- `src/run_experiments.py`, `src/make_figures.py`: the experiment entry point and the figure generation.
- `src/architecture_sweep.py`: the MLP depth, width and shape sensitivity analysis.

Dataset source: Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton, University of Toronto, [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html). 

## Assistance declaration

Generative AI assistance was used to create the initial project scaffold, README and analysis code. In Milestone 2 it was also used for the implementation plan, the experiment and figure code, and a draft of the write-up. See the full declaration in [milestoneDetails/milestone2.md](milestoneDetails/milestone2.md#repository-and-assistance-declaration).
