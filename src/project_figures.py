"""Whole-project comparison figures: every model on the same 10,000 validation images.

Reads saved predictions only (no training):
    results/predictions_val.npz        logistic regression, PCA -> kNN, MLP
    results/cnn/predictions_val.npz    CNN ablation ladder (seed 0)
Writes figures/project/:
    model_comparison.png      validation macro-F1 per model (+ one-time test scores)
    per_class_f1_heatmap.png  F1 per class and model
    confused_pairs.png        errors per confused class pair and model
    error_breakdown.png       errors split into animal<->animal, vehicle<->vehicle, across groups

    python src/project_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "figures" / "project"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
ANIMALS, VEHICLES = {2, 3, 4, 5, 6, 7}, {0, 1, 8, 9}
PAIRS = [("cat", "dog"), ("automobile", "truck"), ("airplane", "ship"), ("bird", "deer"),
         ("deer", "frog"), ("cat", "frog"), ("deer", "horse"), ("bird", "cat")]
FAMILY_COLOURS = {"baseline": "#9e9e9e", "flat": "#4c78a8", "cnn": "#f58518"}
DPI = 150


def load_models() -> tuple[np.ndarray, list[dict]]:
    flat = np.load(REPO / "results" / "predictions_val.npz")
    cnn = np.load(REPO / "results" / "cnn" / "predictions_val.npz")
    assert np.array_equal(flat["y_val"], cnn["y_val"]), "validation sets differ"
    y = flat["y_val"]
    params = {"B0": 288_298, "B1": 288_746, "B2": 288_746, "B3": 288_746, "B4": 1_148_874}
    models = [
        {"name": "Dummy", "pred": flat["pred_m0"], "family": "baseline", "params": 0},
        {"name": "Logistic\nregression", "pred": flat["pred_m1"], "family": "flat", "params": 30_730},
        {"name": "PCA → kNN", "pred": flat["pred_m2"], "family": "flat", "params": None},
        {"name": "MLP", "pred": flat["pred_m3"], "family": "flat", "params": 1_707_274},
    ]
    for k, p in params.items():
        models.append({"name": f"CNN {k}", "pred": cnn[f"pred_{k}_s0"], "family": "cnn", "params": p})
    for m in models:
        cm = np.zeros((10, 10), int)
        np.add.at(cm, (y, m["pred"]), 1)
        m["cm"] = cm
        tp = np.diag(cm).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            prec, rec = tp / cm.sum(0), tp / cm.sum(1)
            f1 = np.nan_to_num(2 * prec * rec / (prec + rec))
        m["f1"], m["macro_f1"] = f1, float(f1.mean())
    return y, models


def model_comparison(models: list[dict]) -> None:
    mlp_test = json.loads((REPO / "results" / "final_test_result.json").read_text())["macro_f1"]
    cnn_test = json.loads((REPO / "results" / "cnn" / "final_test_result.json").read_text())["test"]["macro_f1"]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(models))
    bars = ax.bar(x, [m["macro_f1"] for m in models], color=[FAMILY_COLOURS[m["family"]] for m in models])
    for xi, m in zip(x, models):
        label = f"{m['macro_f1']:.3f}"
        ax.text(xi, m["macro_f1"] + 0.012, label, ha="center", fontsize=9)
        if m["params"]:
            ax.text(xi, 0.02, f"{m['params'] / 1e3:,.0f}k", ha="center", fontsize=7.5, color="white", rotation=90,
                    va="bottom")
    idx = {m["name"]: i for i, m in enumerate(models)}
    test_x = [idx["MLP"] + 0.3, idx["CNN B4"] + 0.3]
    ax.scatter(test_x, [mlp_test, cnn_test], marker="D", color="black", zorder=3, label="One-time test macro-F1")
    for tx, tv in zip(test_x, (mlp_test, cnn_test)):
        ax.text(tx + 0.08, tv - 0.045, f"test\n{tv:.3f}", fontsize=8, ha="left")
    ax.set_xticks(x, [m["name"] for m in models], fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Validation macro-F1 (same 10,000 images)")
    ax.set_title("Every model on the same validation set (bar labels inside = trainable parameters)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOURS.values()]
    ax.legend(handles + [ax.collections[0]],
              ["Baseline", "Flattened-pixel models", "Convolutional models", "One-time test macro-F1"],
              loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=DPI)
    plt.close(fig)
    del bars


def per_class_heatmap(models: list[dict]) -> None:
    shown = [m for m in models if m["name"] in ("Logistic\nregression", "PCA → kNN", "MLP", "CNN B0", "CNN B2", "CNN B4")]
    data = np.array([m["f1"] for m in shown]).T
    order = np.argsort(data[:, -1])  # hardest class for the final CNN at the top
    data = data[order]
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    im = ax.imshow(data, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(shown)), [m["name"].replace("\n", " ") for m in shown], rotation=20, ha="right")
    ax.set_yticks(range(10), [CLASSES[i] for i in order])
    for i in range(10):
        for j in range(len(shown)):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if data[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=ax, label="F1 (validation)")
    ax.set_title("Per-class F1 by model (rows sorted by final CNN difficulty)")
    fig.tight_layout()
    fig.savefig(OUT / "per_class_f1_heatmap.png", dpi=DPI)
    plt.close(fig)


def confused_pairs(models: list[dict]) -> None:
    shown = [m for m in models if m["family"] != "baseline"]
    data = np.array([[m["cm"][CLASSES.index(a), CLASSES.index(b)] + m["cm"][CLASSES.index(b), CLASSES.index(a)]
                      for m in shown] for a, b in PAIRS])
    fig, ax = plt.subplots(figsize=(11, 5.2))
    im = ax.imshow(data, cmap="Reds", aspect="auto")
    ax.set_xticks(range(len(shown)), [m["name"].replace("\n", " ") for m in shown], rotation=20, ha="right")
    ax.set_yticks(range(len(PAIRS)), [f"{a} ↔ {b}" for a, b in PAIRS])
    for i in range(len(PAIRS)):
        for j in range(len(shown)):
            ax.text(j, i, str(data[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if data[i, j] > data.max() * 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Validation errors (both directions)")
    ax.set_title("Where each model's errors go: confused class pairs")
    fig.tight_layout()
    fig.savefig(OUT / "confused_pairs.png", dpi=DPI)
    plt.close(fig)


def error_breakdown(models: list[dict]) -> None:
    shown = [m for m in models if m["family"] != "baseline"]
    groups = {"animal ↔ animal": [], "vehicle ↔ vehicle": [], "animal ↔ vehicle": []}
    for m in shown:
        cm = m["cm"]
        aa = sum(cm[i, j] for i in ANIMALS for j in ANIMALS if i != j)
        vv = sum(cm[i, j] for i in VEHICLES for j in VEHICLES if i != j)
        total = cm.sum() - np.trace(cm)
        groups["animal ↔ animal"].append(aa)
        groups["vehicle ↔ vehicle"].append(vv)
        groups["animal ↔ vehicle"].append(total - aa - vv)
    x = np.arange(len(shown))
    fig, ax = plt.subplots(figsize=(11, 5.2))
    bottom = np.zeros(len(shown))
    for (label, values), colour in zip(groups.items(), ("#e45756", "#4c78a8", "#bab0ac")):
        ax.bar(x, values, bottom=bottom, label=label, color=colour)
        bottom += np.array(values)
    for xi, total, aa in zip(x, bottom, groups["animal ↔ animal"]):
        ax.text(xi, total + 60, f"{int(total):,}\n({aa / total:.0%} animal)", ha="center", fontsize=8)
    ax.set_xticks(x, [m["name"].replace("\n", " ") for m in shown], rotation=20, ha="right")
    ax.set_ylabel("Validation errors (of 10,000)")
    ax.set_ylim(0, max(bottom) * 1.18)
    ax.set_title("Error count and type by model: errors fall, and what is left is mostly animal ↔ animal")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "error_breakdown.png", dpi=DPI)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _, models = load_models()
    model_comparison(models)
    per_class_heatmap(models)
    confused_pairs(models)
    error_breakdown(models)
    print(f"Saved project figures to {OUT}")


if __name__ == "__main__":
    main()
