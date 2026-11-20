"""MLP architecture sensitivity analysis: hidden-layer depth, width and shape.

Every architecture is tested with the same settings as the chosen MLP (alpha=0.1, ReLU,
Adam, batch 256, early stopping) and the same protocol as run_experiments.py:
  1. 3-fold stratified CV (macro-F1) on the fixed 10,000-image tuning subsample;
  2. fit on all 40,000 training images, evaluate on the 10,000 validation images.

Decision rule (fixed before running): the official test set was already used once for
hidden=(512, 256), so this sweep does NOT change the reported final model. It is a
sensitivity analysis; a clearly better architecture is reported as a next-step finding.
The test set is never loaded into any model here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
# Make src/ importable inside joblib worker processes too.
os.environ["PYTHONPATH"] = str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.model_selection import GridSearchCV, StratifiedKFold  # noqa: E402

from data import get_splits, stratified_subsample  # noqa: E402
from models import build_pipeline  # noqa: E402
from run_experiments import SEED, fit_and_evaluate, log, write_json  # noqa: E402

REPO_ROOT = SRC.parent
ALPHA = 0.1

# (label, hidden_layer_sizes, which decision it tests)
ARCHITECTURES: list[tuple[tuple[int, ...], str]] = [
    ((256,), "1 layer, narrow"),
    ((512,), "1 layer, medium"),
    ((1024,), "1 layer, wide"),
    ((512, 256), "2 layers, funnel (chosen model)"),
    ((512, 512), "2 layers, constant width"),
    ((1024, 512), "2 layers, wide funnel"),
    ((512, 256, 128), "3 layers, funnel"),
]


def n_parameters(hidden: tuple[int, ...], n_in: int = 3072, n_out: int = 10) -> int:
    sizes = [n_in, *hidden, n_out]
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def _fit_one(hidden: tuple[int, ...], X_train, y_train, X_val, y_val) -> dict[str, Any]:
    params = {"mlpclassifier__hidden_layer_sizes": hidden, "mlpclassifier__alpha": ALPHA}
    model, metrics, _, _ = fit_and_evaluate("m3", params, X_train, y_train, X_val, y_val)
    mlp = model.named_steps["mlpclassifier"]
    return {
        "val_accuracy": metrics["accuracy"],
        "val_macro_f1": metrics["macro_f1"],
        "val_per_class_f1": {c: v["f1"] for c, v in metrics["per_class"].items()},
        "fit_time_s_parallel": metrics["fit_time_s"],
        "epochs_run": int(mlp.n_iter_),
        "best_epoch": int(np.argmax(mlp.validation_scores_)) + 1,
        "final_training_loss": float(mlp.loss_),
        "best_internal_validation_accuracy": float(mlp.best_validation_score_),
    }


def markdown_table(rows: list[dict[str, Any]]) -> str:
    out = (
        "| Hidden layers | Tests | Parameters | CV macro-F1 (10k, 3-fold) | Val macro-F1 (40k fit) "
        "| Val accuracy | Best epoch / epochs run | Final training loss |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    for r in rows:
        out += (
            f"| {r['hidden']} | {r['tests']} | {r['parameters']:,} "
            f"| {r['cv_macro_f1']:.3f} ± {r['cv_macro_f1_std']:.3f} | {r['val_macro_f1']:.3f} "
            f"| {r['val_accuracy']:.3f} | {r['best_epoch']} / {r['epochs_run']} "
            f"| {r['final_training_loss']:.2f} |\n"
        )
    return out


def plot(rows: list[dict[str, Any]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6.5))
    markers = {1: "o", 2: "s", 3: "^"}
    for r in rows:
        depth = len(r["hidden_tuple"])
        colour = "tab:red" if r["hidden_tuple"] == (512, 256) else "tab:blue"
        ax.scatter(r["parameters"], r["val_macro_f1"], marker=markers[depth], s=90, color=colour, zorder=3)
        ax.scatter(r["parameters"], r["cv_macro_f1"], marker=markers[depth], s=90,
                   facecolors="none", edgecolors=colour, zorder=3)
        ax.annotate(str(r["hidden_tuple"]), (r["parameters"], r["val_macro_f1"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Trainable parameters (log scale)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("MLP architecture sweep (alpha = 0.1)\n"
                 "filled = validation (fit on 40k), hollow = CV on 10k subsample; "
                 "○ 1 layer, □ 2 layers, △ 3 layers; red = chosen model")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=REPO_ROOT / "cifar-10-python.tar.gz")
    parser.add_argument("--quick", action="store_true", help="Smoke test on 2,000 / 5,000 images")
    parser.add_argument("--val-jobs", type=int, default=4,
                        help="Architectures fitted in parallel on the 40k set (RAM: ~1.5 GB each)")
    args = parser.parse_args()

    suffix = "quick" if args.quick else ""
    out_dir = REPO_ROOT / "results" / suffix
    fig_dir = REPO_ROOT / "figures" / suffix
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    log("Loading CIFAR-10 ...")
    splits = get_splits(args.archive)
    X_tune, y_tune = stratified_subsample(splits.X_train, splits.y_train, 2000 if args.quick else 10000)
    X_train, y_train = splits.X_train, splits.y_train
    if args.quick:
        X_train, y_train = stratified_subsample(X_train, y_train, 5000)
    del splits.X_test, splits.y_test  # never used here

    hiddens = [h for h, _ in ARCHITECTURES]
    log(f"CV over {len(hiddens)} architectures on {len(y_tune)} images ...")
    start = time.perf_counter()
    model = build_pipeline("m3", random_state=SEED)
    model.set_params(mlpclassifier__alpha=ALPHA)
    search = GridSearchCV(
        model,
        {"mlpclassifier__hidden_layer_sizes": hiddens},
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
        n_jobs=-1,
        refit=False,
        error_score="raise",
    )
    search.fit(X_tune, y_tune)
    cv_time = time.perf_counter() - start
    log(f"  CV done in {cv_time:.0f}s")

    log(f"Fitting each architecture on {len(y_train)} images, {args.val_jobs} in parallel ...")
    start = time.perf_counter()
    val_results = Parallel(n_jobs=args.val_jobs)(
        delayed(_fit_one)(h, X_train, y_train, splits.X_val, splits.y_val) for h in hiddens
    )
    val_time = time.perf_counter() - start
    log(f"  validation fits done in {val_time:.0f}s")

    rows = []
    cvr = search.cv_results_
    for i, (hidden, tests) in enumerate(ARCHITECTURES):
        rows.append({
            "hidden": str(hidden),
            "hidden_tuple": hidden,
            "tests": tests,
            "parameters": n_parameters(hidden),
            "cv_macro_f1": float(cvr["mean_test_score"][i]),
            "cv_macro_f1_std": float(cvr["std_test_score"][i]),
            "cv_mean_fit_time_s": float(cvr["mean_fit_time"][i]),
            **val_results[i],
        })
        log(f"  {str(hidden):<16} CV {rows[-1]['cv_macro_f1']:.4f}  val {rows[-1]['val_macro_f1']:.4f}")

    result = {
        "description": __doc__,
        "fixed_settings": {"alpha": ALPHA, "activation": "relu", "solver": "adam", "batch_size": 256,
                           "learning_rate_init": 1e-3, "early_stopping": True, "n_iter_no_change": 10,
                           "random_state": SEED},
        "protocol": {"cv": "3-fold StratifiedKFold on the 10k tuning subsample",
                     "validation": f"fit on {len(y_train)} training images, evaluated on {len(splits.y_val)} validation images",
                     "test_set": "not used"},
        "note_on_timing": "Validation fits ran concurrently, so fit_time_s_parallel is inflated and only "
                          "comparable within this sweep.",
        "cv_time_s": cv_time,
        "validation_time_s": val_time,
        "architectures": [{k: v for k, v in r.items() if k != "hidden_tuple"} for r in rows],
    }
    write_json(out_dir / "architecture_sweep.json", result)
    (out_dir / "architecture_sweep_table.md").write_text(markdown_table(rows), encoding="utf-8")
    plot(rows, fig_dir / "mlp_architecture_sweep.png")
    log(f"Saved results to {out_dir / 'architecture_sweep.json'} and figure to {fig_dir}")


if __name__ == "__main__":
    main()
