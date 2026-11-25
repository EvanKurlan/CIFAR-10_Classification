from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cnn_common import REPO_ROOT, keras, log, read_json  # noqa: E402
from cnn_eval import expected_calibration_error, milestone2_pair_counts  # noqa: E402
from cnn_models import EXPERIMENTS, augmentation  # noqa: E402
from cifar_baseline import CLASS_NAMES, load_dataset  # noqa: E402
from make_figures import _draw_cm  # noqa: E402

DPI = 150
M2_RESULTS = REPO_ROOT / "results"
ABLATION_ORDER = ("A", "B0", "B1", "B2", "B3", "B4")


# ------------------------------------------------------------------ helpers
def _mlp_reference() -> dict[str, Any] | None:
    comp = read_json(M2_RESULTS / "comparison_results.json")
    if "m3" not in comp.get("models", {}):
        return None
    m3 = dict(comp["models"]["m3"])
    m3["confidence"] = comp.get("error_analysis", {}).get("m3", {}).get("confidence", {})
    seeds = read_json(M2_RESULTS / "mlp_seed_runs.json")
    if seeds:
        m3["seed_mean"], m3["seed_std"] = seeds["mean_macro_f1"], seeds["std_macro_f1"]
    preds_path = M2_RESULTS / "predictions_val.npz"
    if preds_path.is_file():
        preds = np.load(preds_path)
        if "proba_m3" in preds:
            m3["ece"] = expected_calibration_error(preds["proba_m3"], preds["y_val"])["ece"]
    return m3


def _chosen(results: dict[str, Any]) -> tuple[str | None, bool]:
    """The selected variant, or a provisional one (same rule) if --select has not been run."""
    if "selection" in results:
        return results["selection"]["chosen"], True
    from run_cnn import select_experiment

    try:
        return select_experiment(results.get("runs", {}))["chosen"], False
    except SystemExit:
        return None, False


def _seed_stats(runs: dict[str, Any], name: str) -> tuple[list[float], list[int]]:
    seeds = sorted(r["seed"] for r in runs.values() if r["experiment"] == name)
    return [runs[f"{name}_s{s}"]["validation"]["macro_f1"] for s in seeds], seeds


def _fmt_seeds(values: list[float]) -> str:
    if len(values) < 2:
        return "—"
    return f"{np.mean(values):.3f} ± {np.std(values):.3f} (n={len(values)})"


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ tables
def ablation_table(runs: dict[str, Any], mlp: dict[str, Any] | None) -> str:
    header = ("| Run | Description | Trainable params | Holdout macro-F1 | Val macro-F1 | Val accuracy "
              "| Best epoch / epochs | Fit time (s) | s/epoch | ECE (before → after T) | Errors with p > 0.8 |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|\n")
    rows = []
    if mlp:
        rows.append(f"| MLP (Milestone 2) | {mlp['settings']} | {mlp['n_parameters']:,} | — "
                    f"| {mlp['macro_f1']:.3f} | {mlp['accuracy']:.3f} | — | {mlp['fit_time_s']:.0f} | — "
                    f"| {mlp.get('ece', float('nan')):.3f} | "
                    f"{mlp['confidence'].get('share_of_errors_with_max_prob_above_0.8', float('nan')):.1%} |")
    for name in ABLATION_ORDER:
        r = runs.get(f"{name}_s0")
        if r is None:
            continue
        c = r["calibration"]
        rows.append(
            f"| {name} | {r['description']} | {r['trainable_parameters']:,} "
            f"| {r['early_stop_holdout']['macro_f1']:.3f} | {r['validation']['macro_f1']:.3f} "
            f"| {r['validation']['accuracy']:.3f} | {r['best_epoch']} / {r['epochs_run']} "
            f"| {r['fit_time_s']:.0f} | {r['seconds_per_epoch']:.1f} "
            f"| {c['before']['ece']:.3f} → {c['after']['ece']:.3f} "
            f"| {c['before']['share_of_errors_with_max_prob_above_0.8']:.1%} → "
            f"{c['after']['share_of_errors_with_max_prob_above_0.8']:.1%} |")
    return header + "\n".join(rows) + "\n"


def comparison_tables(runs: dict[str, Any], mlp: dict[str, Any] | None, chosen: str) -> str:
    entries: list[tuple[str, dict[str, Any] | None, list[float]]] = []
    for name in ("A", chosen):
        if f"{name}_s0" in runs and all(name != e[0] for e in entries):
            entries.append((name, runs[f"{name}_s0"], _seed_stats(runs, name)[0]))
    out = ["| Model | Trainable params | Val accuracy | Val macro-F1 (seed 0) | Val macro-F1 over seeds "
           "| Fit time (s) | Predict time (s) | ECE | Errors with p > 0.8 |",
           "|---|---|---|---|---|---|---|---|---|"]
    if mlp:
        seeds = (f"{mlp['seed_mean']:.3f} ± {mlp['seed_std']:.3f} (n=3)" if "seed_mean" in mlp else "—")
        out.append(f"| MLP (512, 256) | {mlp['n_parameters']:,} | {mlp['accuracy']:.3f} | {mlp['macro_f1']:.3f} "
                   f"| {seeds} | {mlp['fit_time_s']:.0f} | {mlp['predict_time_s']:.2f} "
                   f"| {mlp.get('ece', float('nan')):.3f} "
                   f"| {mlp['confidence'].get('share_of_errors_with_max_prob_above_0.8', float('nan')):.1%} |")
    for name, r, seed_f1 in entries:
        label = f"{name}: {r['description']}" + (" (chosen)" if name == chosen else "")
        out.append(f"| {label} | {r['trainable_parameters']:,} | {r['validation']['accuracy']:.3f} "
                   f"| {r['validation']['macro_f1']:.3f} | {_fmt_seeds(seed_f1)} | {r['fit_time_s']:.0f} "
                   f"| {r['validation']['predict_time_s']:.2f} | {r['calibration']['before']['ece']:.3f} "
                   f"| {r['calibration']['before']['share_of_errors_with_max_prob_above_0.8']:.1%} |")

    # Confused pairs (both directions) for the Milestone 2 MLP's top-5 pairs.
    cols = (["MLP"] if mlp else []) + [name for name, _, _ in entries]
    counts = ([milestone2_pair_counts(mlp["confusion_matrix"])] if mlp else []) + \
             [r["error_analysis"]["milestone2_pairs"] for _, r, _ in entries]
    out += ["", "**Milestone 2's most confused pairs (validation errors, both directions, seed 0):**", "",
            "| Pair | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for pair in counts[0]:
        out.append(f"| {pair} | " + " | ".join(str(c[pair]) for c in counts) + " |")
    chosen_run = runs[f"{chosen}_s0"]
    out += ["", f"**{chosen}: most confused pairs now:** " + ", ".join(
        f"{p['pair']} ({p['total_confusions']})" for p in chosen_run["error_analysis"]["symmetric_pairs"])]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ figures
def ablation_chart(runs: dict[str, Any], mlp: dict[str, Any] | None, fig_dir: Path) -> None:
    names = [n for n in ABLATION_ORDER if f"{n}_s0" in runs]
    if not names:
        return
    x = np.arange(len(names))
    es = [runs[f"{n}_s0"]["early_stop_holdout"]["macro_f1"] for n in names]
    val = [runs[f"{n}_s0"]["validation"]["macro_f1"] for n in names]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - 0.2, es, 0.4, label="Early-stop holdout (4k, used for selection)")
    ax.bar(x + 0.2, val, 0.4, label="Validation (10k, comparison only)")
    for xi, v in zip(x, val):
        ax.text(xi + 0.2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    if mlp:
        ax.axhline(mlp["macro_f1"], color="grey", ls="--", lw=1, label=f"MLP validation ({mlp['macro_f1']:.3f})")
    ax.set_xticks(x, [f"{n}\n{runs[f'{n}_s0']['trainable_parameters'] / 1e3:.0f}k params" for n in names])
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1)
    ax.set_title("Plan B ablation ladder (seed 0): each step adds one component")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, fig_dir / "ablation_chart.png")


def ablation_learning_curves(runs: dict[str, Any], fig_dir: Path) -> None:
    names = [n for n in ABLATION_ORDER if f"{n}_s0" in runs]
    if not names:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    for n in names:
        h = runs[f"{n}_s0"]["history"]
        ep = np.arange(1, len(h["loss"]) + 1)
        line, = ax1.plot(ep, h["val_accuracy"], label=n)
        ax1.plot(ep, h["accuracy"], color=line.get_color(), ls=":", lw=1)
        ax2.plot(ep, h["val_loss"], color=line.get_color(), label=n)
    ax1.set(xlabel="Epoch", ylabel="Accuracy", title="Holdout accuracy (solid) and training accuracy (dotted)")
    ax2.set(xlabel="Epoch", ylabel="Cross-entropy", title="Holdout loss")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    _save(fig, fig_dir / "ablation_learning_curves.png")


def learning_curve(run: dict[str, Any], fig_dir: Path) -> None:
    h, name = run["history"], run["experiment"]
    ep = np.arange(1, len(h["loss"]) + 1)
    best = run["best_epoch"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    augmented = run.get("config", {}).get("augment", False)
    ax1.plot(ep, h["accuracy"], label="Training (augmented batches)" if augmented else "Training")
    ax1.plot(ep, h["val_accuracy"], label="Early-stop holdout")
    ax1.set(xlabel="Epoch", ylabel="Accuracy", title="Accuracy")
    ax2.plot(ep, h["loss"], label="Training loss")
    ax2.plot(ep, h["val_loss"], label="Holdout loss")
    ax2.set(xlabel="Epoch", ylabel="Cross-entropy", title="Loss and learning rate")
    ax3 = ax2.twinx()
    ax3.step(ep, h["learning_rate"], where="post", color="tab:green", ls="--", label="Learning rate")
    ax3.set_yscale("log")
    ax3.set_ylabel("Learning rate", color="tab:green")
    for ax in (ax1, ax2):
        ax.axvline(best, color="grey", ls=":", lw=1)
        ax.grid(alpha=0.3)
    ax1.legend(loc="lower right")
    lines = ax2.get_legend_handles_labels()[0] + ax3.get_legend_handles_labels()[0]
    labels = ax2.get_legend_handles_labels()[1] + ax3.get_legend_handles_labels()[1]
    ax2.legend(lines, labels, loc="upper right")
    fig.suptitle(f"{name} (seed {run['seed']}): best holdout epoch {best} of {run['epochs_run']} (dotted line)")
    _save(fig, fig_dir / f"learning_curve_{name}.png")


def confusion_matrix_figure(run: dict[str, Any], fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 8))
    im = _draw_cm(ax, run["validation"]["confusion_matrix"],
                  f"{run['experiment']}: validation confusion matrix (row-normalised = recall)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Proportion of true class")
    _save(fig, fig_dir / f"confusion_matrix_{run['experiment']}.png")


def per_class_f1_figure(runs: dict[str, Any], mlp: dict[str, Any] | None, chosen: str, fig_dir: Path) -> None:
    series = []
    if mlp:
        series.append(("MLP (Milestone 2)", mlp["per_class"]))
    for name in dict.fromkeys(("A", chosen)):
        if f"{name}_s0" in runs:
            series.append((f"{name}: {runs[f'{name}_s0']['description']}", runs[f"{name}_s0"]["validation"]["per_class"]))
    x, width = np.arange(10), 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(12, 6))
    for k, (label, per_class) in enumerate(series):
        ax.bar(x + (k - (len(series) - 1) / 2) * width, [per_class[c]["f1"] for c in CLASS_NAMES], width, label=label)
    ax.set_xticks(x, CLASS_NAMES, rotation=30, ha="right")
    ax.set(ylabel="F1 score (validation)", ylim=(0, 1), title="Per-class F1: MLP vs CNNs")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _save(fig, fig_dir / f"per_class_f1_{chosen}.png")


def misclassified_figure(run: dict[str, Any], preds: dict[str, np.ndarray], archive: Path, fig_dir: Path,
                         per_pair: int = 6) -> None:
    key = f"{run['experiment']}_s{run['seed']}"
    if f"pred_{key}" not in preds:
        return
    train_images, _, _, _ = load_dataset(archive)
    images = train_images[preds["val_indices"]].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    y_val, y_pred, proba = preds["y_val"], preds[f"pred_{key}"], preds[f"proba_{key}"]
    pairs = run["error_analysis"]["top_confusions"][:3]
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
                ax.imshow(images[i], interpolation="nearest")
                ax.set_title(f"true {pair['true']}\npred {pair['predicted']} ({proba[i, p]:.2f})", fontsize=8)
    fig.suptitle(f"{run['experiment']}: random validation errors from the 3 most frequent confusions\n"
                 "(value in brackets = predicted-class probability)")
    _save(fig, fig_dir / f"misclassified_{run['experiment']}.png")


def first_layer_filters(run: dict[str, Any], models_dir: Path, fig_dir: Path) -> None:
    path = models_dir / (run.get("model_file") or "")
    if not path.is_file():
        return
    model = keras.saving.load_model(path)
    conv = next(layer for layer in model.layers if isinstance(layer, keras.layers.Conv2D))
    kernels = keras.ops.convert_to_numpy(conv.kernel)  # (3, 3, 3, filters)
    n = kernels.shape[-1]
    cols = 8
    fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(cols * 1.1, np.ceil(n / cols) * 1.1))
    for k, ax in enumerate(np.atleast_1d(axes).flat):
        ax.axis("off")
        if k < n:
            w = kernels[..., k]
            ax.imshow((w - w.min()) / (w.max() - w.min() + 1e-12), interpolation="nearest")
    fig.suptitle(f"{run['experiment']}: first-layer 3×3 filters as RGB (min-max scaled per filter)")
    _save(fig, fig_dir / f"first_layer_filters_{run['experiment']}.png")
    del model
    keras.backend.clear_session()


def reliability_figure(run: dict[str, Any], fig_dir: Path) -> None:
    c = run["calibration"]
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1, label="Perfect calibration")
    for key, label in (("before", "Before"), ("after", f"After temperature scaling (T={c['temperature']:.2f})")):
        bins = [b for b in c[key]["reliability"] if b["count"] > 0]
        ax.plot([b["mean_confidence"] for b in bins], [b["accuracy"] for b in bins], marker="o",
                label=f"{label}: ECE {c[key]['ece']:.3f}")
    ax.set(xlabel="Mean predicted confidence (bin)", ylabel="Accuracy (bin)", xlim=(0, 1), ylim=(0, 1),
           title=f"{run['experiment']}: reliability on validation ({c['ece_bins']} bins)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    _save(fig, fig_dir / f"reliability_{run['experiment']}.png")


def data_check_figure(data: Any, fig_dir: Path, n: int = 10) -> None:
    """Row 1: training images after the NHWC reshape (labels must match the pictures).
    Rows 2-3: the same images after two random draws of the training augmentation."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(data.y_fit), size=n, replace=False)
    images = data.X_fit[idx]
    aug = augmentation(seed=0)
    rows = [images] + [keras.ops.convert_to_numpy(aug(images, training=True)) for _ in range(2)]
    titles = ["original", "augmented (draw 1)", "augmented (draw 2)"]
    fig, axes = plt.subplots(3, n, figsize=(1.6 * n, 5.4))
    for r, (row_images, title) in enumerate(zip(rows, titles)):
        for k in range(n):
            ax = axes[r, k]
            ax.imshow(np.clip(row_images[k], 0, 1), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(CLASS_NAMES[data.y_fit[idx[k]]], fontsize=9)
            if k == 0:
                ax.set_ylabel(title, fontsize=9)
    fig.suptitle("Data check: reshape (top row labels) and training augmentation "
                 "(horizontal flip, ±4 px reflect shift)")
    _save(fig, fig_dir / "data_check.png")
    log(f"Saved {fig_dir / 'data_check.png'}")


# ------------------------------------------------------------------ entry point
def make_report(results_dir: Path, fig_dir: Path, archive: Path) -> None:
    results = read_json(results_dir / "cnn_results.json")
    runs = results.get("runs", {})
    if not runs:
        log("No CNN runs saved yet; nothing to report.")
        return
    fig_dir.mkdir(parents=True, exist_ok=True)
    mlp = _mlp_reference()
    (results_dir / "cnn_ablation_table.md").write_text(ablation_table(runs, mlp), encoding="utf-8")
    ablation_chart(runs, mlp, fig_dir)
    ablation_learning_curves(runs, fig_dir)

    chosen, final = _chosen(results)
    if chosen is None or f"{chosen}_s0" not in runs:
        log("Report: ablation table and charts written (no B variant to detail yet).")
        return
    if not final:
        log(f"Report: --select has not been run; detailing the provisional choice {chosen}.")
    run = runs[f"{chosen}_s0"]
    (results_dir / "cnn_comparison_table.md").write_text(
        ("" if final else "_Provisional: --select has not been run yet._\n\n")
        + comparison_tables(runs, mlp, chosen), encoding="utf-8")
    preds_path = results_dir / "predictions_val.npz"
    preds = dict(np.load(preds_path)) if preds_path.is_file() else {}
    learning_curve(run, fig_dir)
    confusion_matrix_figure(run, fig_dir)
    per_class_f1_figure(runs, mlp, chosen, fig_dir)
    misclassified_figure(run, preds, archive, fig_dir)
    first_layer_filters(run, results_dir / "models", fig_dir)
    reliability_figure(run, fig_dir)
    log(f"Report: tables in {results_dir}, figures in {fig_dir}")


__all__ = ["make_report", "data_check_figure", "EXPERIMENTS"]
