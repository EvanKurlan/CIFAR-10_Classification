"""Usage (from the repository root):
    python src/cnn/check_gpu.py                                  # Phase 0: GPU check + speed benchmark
    python src/cnn/run_cnn.py --check-data                       # save the reshape/augmentation check figure
    python src/cnn/run_cnn.py --quick                            # smoke test (5k images, 3 epochs) -> results/cnn/quick
    python src/cnn/run_cnn.py                                    # ablation ladder A, B0-B4 with seed 0
    python src/cnn/run_cnn.py --select                           # apply the pre-registered selection rule
    python src/cnn/run_cnn.py --experiments selected --seeds 1 2 # repeat seeds for the chosen variant
    python src/cnn/run_cnn.py --report                           # rebuild tables and figures only
    python src/cnn/run_cnn.py --final-test                       # ONE-TIME test evaluation of the chosen variant

Protocol: models train on 36,000 images, early stopping and model selection use a 4,000-image
holdout taken from the 40,000 training images, and every model is scored on the same
10,000 validation images. The test set is only touched by --final-test.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any

import numpy as np

from cnn_common import (
    DEFAULT_ARCHIVE, FULL_SETTINGS, NOISE_THRESHOLD, QUICK_SETTINGS, RESULTS_DIR, FIGURES_DIR,
    device_summary, keras, log, read_json, set_log_file, write_json,
)
from cnn_data import load_cnn_data, load_final_test_data
from cnn_eval import evaluate_run
from cnn_models import EXPERIMENTS, SELECTION_CANDIDATES
from cnn_train import train_experiment

RESULTS_FILE = "cnn_results.json"
PREDICTIONS_FILE = "predictions_val.npz"
FINAL_TEST_FILE = "final_test_result.json"
FINAL_SEED = 0

PROTOCOL = {
    "fit": "36,000 images: Milestone 2 training split minus the early-stopping holdout",
    "early_stop_holdout": "4,000 images: stratified 10% of the 40,000 Milestone 2 training images (seed 42); "
                          "used for early stopping, LR schedule, temperature fitting and model selection",
    "evaluation": "10,000 Milestone 2 validation images (seed 42), identical to every Milestone 2 model",
    "test": "official test set, only used once by --final-test",
    "selection_rule": f"highest early-stop-holdout macro-F1 among {', '.join(SELECTION_CANDIDATES)} (seed 0); "
                      f"if a variant with fewer parameters is within {NOISE_THRESHOLD} of the best, choose it",
}


def run_key(name: str, seed: int) -> str:
    return f"{name}_s{seed}"


def free_memory() -> None:
    keras.backend.clear_session()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ------------------------------------------------------------------ selection
def select_experiment(runs: dict[str, Any]) -> dict[str, Any]:
    """Pre-registered rule: best ES-holdout macro-F1 (seed 0); prefer fewer parameters within noise."""
    candidates = [runs[run_key(n, 0)] for n in SELECTION_CANDIDATES if run_key(n, 0) in runs]
    if not candidates:
        raise SystemExit("No seed-0 runs of B0-B4 found. Run the ablation ladder first.")
    ranked = sorted(candidates, key=lambda r: r["early_stop_holdout"]["macro_f1"], reverse=True)
    best_f1 = ranked[0]["early_stop_holdout"]["macro_f1"]
    within = [r for r in ranked if best_f1 - r["early_stop_holdout"]["macro_f1"] <= NOISE_THRESHOLD]
    chosen = min(within, key=lambda r: r["trainable_parameters"])
    return {
        "chosen": chosen["experiment"],
        "rule": PROTOCOL["selection_rule"],
        "best_by_holdout": ranked[0]["experiment"],
        "within_noise_of_best": [r["experiment"] for r in within],
        "ranking": [
            {"experiment": r["experiment"],
             "early_stop_macro_f1": r["early_stop_holdout"]["macro_f1"],
             "trainable_parameters": r["trainable_parameters"]}
            for r in ranked
        ],
        "complete": all(run_key(n, 0) in runs for n in SELECTION_CANDIDATES),
    }


# ------------------------------------------------------------------ commands
def run_training(args: argparse.Namespace, out: Path) -> None:
    settings = QUICK_SETTINGS if args.quick else FULL_SETTINGS
    results = read_json(out / RESULTS_FILE)
    results.setdefault("protocol", PROTOCOL)
    runs = results.setdefault("runs", {})
    names = []
    for name in args.experiments:
        if name == "selected":
            if "selection" not in results:
                raise SystemExit("No selection saved yet. Run --select after the ablation ladder.")
            name = results["selection"]["chosen"]
        names.append(name)

    npz_path = out / PREDICTIONS_FILE
    preds: dict[str, np.ndarray] = dict(np.load(npz_path)) if npz_path.is_file() else {}
    data = load_cnn_data(args.archive, quick=args.quick)
    preds["y_val"], preds["val_indices"] = data.y_eval, data.eval_indices
    log(f"Data: {data.summary()}")

    total = len(names) * len(args.seeds)
    done = 0
    for name in names:
        for seed in args.seeds:
            key = run_key(name, seed)
            label = f"[run {done + 1}/{total} | {100 * done / total:.0f}% of runs done] {key}"
            model, record = train_experiment(EXPERIMENTS[name], data, seed, settings,
                                             model_path=out / "models" / f"{key}.keras",
                                             progress_label=label)
            eval_record, arrays = evaluate_run(model, data, settings.predict_batch_size)
            record.update(eval_record)
            runs[key] = record
            preds[f"pred_{key}"], preds[f"proba_{key}"] = arrays["pred"], arrays["proba"]
            # Save after every run so a crash or interruption loses at most one run.
            write_json(out / RESULTS_FILE, results)
            np.savez_compressed(npz_path, **preds)
            v = record["validation"]
            log(f"  {key}: holdout macro-F1 {record['early_stop_holdout']['macro_f1']:.4f} | "
                f"validation macro-F1 {v['macro_f1']:.4f}, accuracy {v['accuracy']:.4f} | "
                f"ECE {record['calibration']['before']['ece']:.3f} -> "
                f"{record['calibration']['after']['ece']:.3f} (T={record['calibration']['temperature']:.2f})")
            del model
            free_memory()
            done += 1
            log(f"[{100 * done / total:.0f}% of runs done] finished {key}")


def run_select(out: Path) -> None:
    results = read_json(out / RESULTS_FILE)
    selection = select_experiment(results.get("runs", {}))
    if not selection["complete"]:
        log("WARNING: not every B variant has a seed-0 run; the selection is provisional.")
    results["selection"] = selection
    write_json(out / RESULTS_FILE, results)
    for r in selection["ranking"]:
        log(f"  {r['experiment']}: holdout macro-F1 {r['early_stop_macro_f1']:.4f}, "
            f"{r['trainable_parameters']:,} parameters")
    log(f"Selected {selection['chosen']} (best by holdout: {selection['best_by_holdout']}; "
        f"within {NOISE_THRESHOLD}: {', '.join(selection['within_noise_of_best'])})")


def run_final_test(args: argparse.Namespace, out: Path) -> None:
    final_path = out / FINAL_TEST_FILE
    if final_path.exists():
        raise SystemExit(f"{final_path} already exists. The test set is evaluated once; delete the "
                         "file only if you deliberately intend to re-open the test set.")
    results = read_json(out / RESULTS_FILE)
    if "selection" not in results:
        raise SystemExit("No selection saved. Run --select (and the seed repeats) first.")
    name = results["selection"]["chosen"]
    data = load_final_test_data(args.archive)
    log(f"FINAL TEST: refitting {name} (seed {FINAL_SEED}) on {data.summary()}")
    model, record = train_experiment(EXPERIMENTS[name], data, FINAL_SEED, FULL_SETTINGS,
                                     model_path=out / "models" / f"final_{name}.keras")
    eval_record, arrays = evaluate_run(model, data, FULL_SETTINGS.predict_batch_size)
    record.update(eval_record)
    record["note"] = ("Refit on all 50,000 training images (45,000 fit / 5,000 early-stop holdout, "
                      "stratified, seed 42), evaluated once on the official test set.")
    write_json(final_path, record)
    np.savez_compressed(out / "predictions_test.npz", y_test=data.y_eval, pred=arrays["pred"],
                        proba=arrays["proba"])
    t = record["test"]
    log(f"  TEST accuracy={t['accuracy']:.4f} macro-F1={t['macro_f1']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS),
                        choices=[*EXPERIMENTS, "selected"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--quick", action="store_true", help="Smoke test: 5k fit images, 3 epochs")
    parser.add_argument("--select", action="store_true", help="Apply the selection rule to saved runs")
    parser.add_argument("--final-test", action="store_true", help="One-time test-set evaluation")
    parser.add_argument("--report", action="store_true", help="Only rebuild tables and figures")
    parser.add_argument("--check-data", action="store_true", help="Save the data/augmentation check figure")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    out = RESULTS_DIR / ("quick" if args.quick else "")
    fig_dir = FIGURES_DIR / ("quick" if args.quick else "")
    set_log_file(out / "run_log.txt")
    log(device_summary())

    from cnn_figures import data_check_figure, make_report

    if args.check_data:
        data_check_figure(load_cnn_data(args.archive), fig_dir)
        return
    if args.final_test:
        run_final_test(args, out)
        return
    if args.select:
        run_select(out)
    elif not args.report:
        run_training(args, out)
    if not args.no_figures:
        make_report(out, fig_dir, args.archive)


if __name__ == "__main__":
    main()
