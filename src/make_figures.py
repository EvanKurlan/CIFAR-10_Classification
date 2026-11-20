"""Create the Milestone 2 figures from saved results (no retraining needed)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cifar_baseline import CLASS_NAMES, load_dataset  # noqa: E402
from models import LEARNED_MODEL_IDS, MODEL_NAMES  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DPI = 150


def _to_rgb(flat: np.ndarray) -> np.ndarray:
    """CIFAR stores channel-first planes (R, G, B); convert to 32x32x3."""
    return flat.reshape(3, 32, 32).transpose(1, 2, 0)


def _normalised(cm: list[list[int]]) -> np.ndarray:
    arr = np.asarray(cm, dtype=float)
    return arr / arr.sum(axis=1, keepdims=True)


def _draw_cm(ax: plt.Axes, cm: list[list[int]], title: str, annotate: bool = True) -> plt.cm.ScalarMappable:
    norm = _normalised(cm)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    if annotate:
        for i in range(10):
            for j in range(10):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    return im


def confusion_best(comp: dict, fig_dir: Path) -> None:
    best = comp["error_analysis"]["best_model"]
    fig, ax = plt.subplots(figsize=(9, 8))
    im = _draw_cm(ax, comp["models"][best]["confusion_matrix"],
                  f"{MODEL_NAMES[best]} — validation confusion matrix (row-normalised = recall)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Proportion of true class")
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrix_best.png", dpi=DPI)
    plt.close(fig)


def confusion_all(comp: dict, fig_dir: Path) -> None:
    ids = [m for m in LEARNED_MODEL_IDS if m in comp["models"]]
    fig, axes = plt.subplots(1, len(ids), figsize=(7 * len(ids), 6.5))
    axes = np.atleast_1d(axes)
    im = None
    for ax, m in zip(axes, ids):
        r = comp["models"][m]
        im = _draw_cm(ax, r["confusion_matrix"], f"{MODEL_NAMES[m]} (macro-F1 {r['macro_f1']:.3f})", annotate=False)
    fig.colorbar(im, ax=axes.tolist(), fraction=0.02, pad=0.02, label="Proportion of true class")
    fig.suptitle("Row-normalised validation confusion matrices, same 10,000 images")
    fig.savefig(fig_dir / "confusion_matrices_all.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def per_class_f1(comp: dict, fig_dir: Path) -> None:
    ids = [m for m in LEARNED_MODEL_IDS if m in comp["models"]]
    x = np.arange(10)
    width = 0.8 / len(ids)
    fig, ax = plt.subplots(figsize=(12, 6))
    for k, m in enumerate(ids):
        f1 = [comp["models"][m]["per_class"][c]["f1"] for c in CLASS_NAMES]
        ax.bar(x + (k - (len(ids) - 1) / 2) * width, f1, width, label=MODEL_NAMES[m])
    ax.axhline(0.1, color="grey", ls="--", lw=1, label="Chance level (0.10)")
    ax.set_xticks(x, CLASS_NAMES, rotation=30, ha="right")
    ax.set_ylabel("F1 score (validation)")
    ax.set_ylim(0, 1)
    ax.set_title("Per-class F1 by model: which classes are hard for every model?")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "per_class_f1.png", dpi=DPI)
    plt.close(fig)


def mlp_learning_curve(comp: dict, fig_dir: Path) -> None:
    r = comp["models"].get("m3")
    if not r or "loss_curve" not in r:
        return
    epochs = np.arange(1, len(r["loss_curve"]) + 1)
    fig, ax1 = plt.subplots(figsize=(9, 6))
    ax1.plot(epochs, r["loss_curve"], color="tab:blue", label="Training loss (cross-entropy)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training loss", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(epochs, r["internal_validation_scores"], color="tab:orange", ls="--",
             label="Early-stopping validation accuracy (10% of training data)")
    ax2.set_ylabel("Internal validation accuracy", color="tab:orange")
    best_epoch = int(np.argmax(r["internal_validation_scores"])) + 1
    ax2.axvline(best_epoch, color="grey", ls=":", lw=1)
    ax2.annotate(f"best epoch {best_epoch}", (best_epoch, max(r["internal_validation_scores"])),
                 textcoords="offset points", xytext=(5, -15), fontsize=9)
    lines = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax1.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax1.legend(lines, labels, loc="center right")
    ax1.set_title(f"MLP learning curve ({r['settings'].split(', relu')[0]})")
    fig.tight_layout()
    fig.savefig(fig_dir / "mlp_learning_curve.png", dpi=DPI)
    plt.close(fig)


def logreg_templates(preds: dict, fig_dir: Path) -> None:
    if "m1_coef" not in preds:
        return
    coef = preds["m1_coef"]
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.5))
    for k, ax in enumerate(axes.flat):
        img = _to_rgb(coef[k])
        img = (img - img.min()) / (img.max() - img.min())
        ax.imshow(img, interpolation="nearest")
        ax.set_title(CLASS_NAMES[k])
        ax.axis("off")
    fig.suptitle("Logistic regression weight templates per class\n"
                 "(coefficients in standardised-pixel space, min-max scaled per class)")
    fig.tight_layout()
    fig.savefig(fig_dir / "logreg_weight_templates.png", dpi=DPI)
    plt.close(fig)


def misclassified(comp: dict, preds: dict, archive: Path, fig_dir: Path, per_pair: int = 6) -> None:
    best = comp["error_analysis"]["best_model"]
    pairs = comp["error_analysis"][best]["top_confusions"][:3]
    train_images, _, _, _ = load_dataset(archive)
    val_images = train_images[preds["val_indices"]]
    y_val, y_pred = preds["y_val"], preds[f"pred_{best}"]
    proba = preds.get(f"proba_{best}")
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(len(pairs), per_pair, figsize=(2 * per_pair, 2.8 * len(pairs)))
    axes = np.atleast_2d(axes)
    for row, pair in enumerate(pairs):
        t, p = CLASS_NAMES.index(pair["true"]), CLASS_NAMES.index(pair["predicted"])
        idx = np.flatnonzero((y_val == t) & (y_pred == p))
        chosen = rng.choice(idx, size=min(per_pair, len(idx)), replace=False)
        for col in range(per_pair):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(chosen):
                i = chosen[col]
                ax.imshow(_to_rgb(val_images[i]), interpolation="nearest")
                conf = f" ({proba[i, p]:.2f})" if proba is not None else ""
                ax.set_title(f"true {pair['true']}\npred {pair['predicted']}{conf}", fontsize=8)
    fig.suptitle(f"{MODEL_NAMES[best]}: random validation errors from the 3 most frequent confusions\n"
                 "(value in brackets = predicted-class probability)")
    fig.tight_layout()
    fig.savefig(fig_dir / "misclassified_examples.png", dpi=DPI)
    plt.close(fig)


def make_all_figures(results_dir: Path, fig_dir: Path, archive: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    comp = json.loads((results_dir / "comparison_results.json").read_text(encoding="utf-8"))
    preds = dict(np.load(results_dir / "predictions_val.npz"))
    confusion_best(comp, fig_dir)
    confusion_all(comp, fig_dir)
    per_class_f1(comp, fig_dir)
    mlp_learning_curve(comp, fig_dir)
    logreg_templates(preds, fig_dir)
    misclassified(comp, preds, archive, fig_dir)
    print(f"Saved figures to {fig_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--figures-dir", type=Path, default=REPO_ROOT / "figures")
    parser.add_argument("--archive", type=Path, default=REPO_ROOT / "cifar-10-python.tar.gz")
    args = parser.parse_args()
    make_all_figures(args.results_dir, args.figures_dir, args.archive)


if __name__ == "__main__":
    main()
