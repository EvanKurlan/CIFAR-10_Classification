"""Tune, fit and compare the Milestone 2 models on the fixed CIFAR-10 validation split.

Protocol (MILESTONE2_PLAN.md §2): tune on a stratified 10k subsample of the 40k training
partition with 3-fold stratified CV (macro-F1), then refit on all 40k training images and
evaluate on the same 10k validation images as the original baseline. The official test
set is only used by --final-test, for one model, after the comparison exists.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cifar_baseline import CLASS_NAMES  # noqa: E402
from data import get_splits, stratified_subsample  # noqa: E402
from evaluate import evaluate, metrics_from_predictions, top_confusions  # noqa: E402
from models import (  # noqa: E402
    LEARNED_MODEL_IDS,
    MODEL_NAMES,
    PARAM_GRIDS,
    build_pipeline,
    describe_settings,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 42
MLP_SEEDS = (0, 1, 2)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(data), indent=2) + "\n", encoding="utf-8")


def params_from_json(params: dict[str, Any]) -> dict[str, Any]:
    """JSON turns tuples into lists; MLP hidden sizes must be tuples again."""
    fixed = dict(params)
    key = "mlpclassifier__hidden_layer_sizes"
    if key in fixed:
        fixed[key] = tuple(fixed[key])
    return fixed


# --------------------------------------------------------------------------- tuning
def tune(model_ids: list[str], X: np.ndarray, y: np.ndarray, out_path: Path) -> dict[str, Any]:
    results = read_json(out_path)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    for model_id in model_ids:
        log(f"Tuning {model_id} ({MODEL_NAMES[model_id]}) on {len(y)} images ...")
        search = GridSearchCV(
            build_pipeline(model_id, random_state=SEED),
            PARAM_GRIDS[model_id],
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            refit=False,
            error_score="raise",
        )
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            search.fit(X, y)
        elapsed = time.perf_counter() - start
        cvr = search.cv_results_
        configs = [
            {
                "params": cvr["params"][i],
                "mean_macro_f1": float(cvr["mean_test_score"][i]),
                "std_macro_f1": float(cvr["std_test_score"][i]),
                "mean_fit_time_s": float(cvr["mean_fit_time"][i]),
                "rank": int(cvr["rank_test_score"][i]),
            }
            for i in range(len(cvr["params"]))
        ]
        best = search.best_index_
        results[model_id] = {
            "model": MODEL_NAMES[model_id],
            "grid": PARAM_GRIDS[model_id],
            "best_params": search.best_params_,
            "best_cv_macro_f1": float(cvr["mean_test_score"][best]),
            "best_cv_macro_f1_std": float(cvr["std_test_score"][best]),
            "tuning_images": int(len(y)),
            "cv": "StratifiedKFold(n_splits=3, shuffle=True, random_state=42)",
            "tuning_time_s": float(elapsed),
            "convergence_warnings_in_main_process": sum(
                issubclass(w.category, ConvergenceWarning) for w in caught
            ),
            "configs": sorted(configs, key=lambda c: c["rank"]),
        }
        log(
            f"  best {search.best_params_} macro-F1={results[model_id]['best_cv_macro_f1']:.4f} "
            f"({elapsed:.0f}s)"
        )
        write_json(out_path, results)
    return results


# ------------------------------------------------------------------ final fit/eval
def fit_and_evaluate(
    model_id: str,
    params: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    random_state: int = SEED,
) -> tuple[Any, dict[str, Any], np.ndarray, np.ndarray | None]:
    model = build_pipeline(model_id, random_state=random_state, n_jobs=-1)
    if params:
        model.set_params(**params)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X_train, y_train)
    fit_time = time.perf_counter() - start
    metrics, y_pred, proba = evaluate(model, X_eval, y_eval)
    metrics["fit_time_s"] = float(fit_time)
    metrics["convergence_warnings"] = [
        str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)
    ]
    metrics["settings"] = describe_settings(model_id, model)
    return model, metrics, y_pred, proba


def model_extras(model_id: str, model: Any) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Diagnostics saved to JSON (first) and arrays saved to the .npz (second)."""
    extras: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}
    if model_id == "m1":
        lr = model.named_steps["logisticregression"]
        extras["n_iter"] = int(np.max(lr.n_iter_))
        arrays["m1_coef"] = lr.coef_.astype(np.float32)
    elif model_id == "m2":
        pca = model.named_steps["pca"]
        extras["explained_variance_retained"] = float(pca.explained_variance_ratio_.sum())
    elif model_id == "m3":
        mlp = model.named_steps["mlpclassifier"]
        extras["n_iter"] = int(mlp.n_iter_)
        extras["final_training_loss"] = float(mlp.loss_)
        extras["best_internal_validation_score"] = float(mlp.best_validation_score_)
        extras["loss_curve"] = [float(v) for v in mlp.loss_curve_]
        extras["internal_validation_scores"] = [float(v) for v in mlp.validation_scores_]
        extras["n_parameters"] = int(
            sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)
        )
    return extras, arrays


def confidence_summary(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    top = proba.max(axis=1)
    correct = y_true == y_pred
    return {
        "mean_max_prob_correct": float(top[correct].mean()),
        "mean_max_prob_incorrect": float(top[~correct].mean()),
        "share_of_errors_with_max_prob_above_0.8": float((top[~correct] > 0.8).mean()),
    }


def error_analysis(models: dict[str, Any], preds: dict[str, np.ndarray], y_val: np.ndarray) -> dict[str, Any]:
    learned = [m for m in LEARNED_MODEL_IDS if m in models]
    if not learned:
        return {}
    best = max(learned, key=lambda m: models[m]["macro_f1"])
    analysis: dict[str, Any] = {"best_model": best, "best_model_name": MODEL_NAMES[best]}
    for m in learned:
        per_class = models[m]["per_class"]
        ranked = sorted(per_class, key=lambda c: per_class[c]["f1"])
        analysis[m] = {
            "hardest_classes_by_f1": [
                {"class": c, "f1": per_class[c]["f1"], "recall": per_class[c]["recall"]}
                for c in ranked[:3]
            ],
            "easiest_classes_by_f1": [
                {"class": c, "f1": per_class[c]["f1"], "recall": per_class[c]["recall"]}
                for c in ranked[-3:][::-1]
            ],
            "top_confusions": top_confusions(models[m]["confusion_matrix"], n=5),
        }
        proba_key = f"proba_{m}"
        if proba_key in preds:
            analysis[m]["confidence"] = confidence_summary(y_val, preds[f"pred_{m}"], preds[proba_key])
    best_pairs = {(p["true"], p["predicted"]) for p in analysis[best]["top_confusions"]}
    analysis["top_confusion_overlap_with_best"] = {
        m: sorted(
            f"{t}->{p}"
            for t, p in best_pairs
            & {(q["true"], q["predicted"]) for q in analysis[m]["top_confusions"]}
        )
        for m in learned
        if m != best
    }
    # Classes confused in both directions (symmetric pairs) for the best model.
    cm = np.asarray(models[best]["confusion_matrix"])
    sym = cm + cm.T
    np.fill_diagonal(sym, 0)
    iu = np.triu_indices_from(sym, k=1)
    order = np.argsort(sym[iu])[::-1][:5]
    analysis["best_model_symmetric_pairs"] = [
        {
            "pair": f"{CLASS_NAMES[iu[0][k]]} <-> {CLASS_NAMES[iu[1][k]]}",
            "total_confusions": int(sym[iu[0][k], iu[1][k]]),
        }
        for k in order
    ]
    return analysis


def comparison_table(models: dict[str, Any], tuning: dict[str, Any], seed_runs: dict[str, Any]) -> str:
    header = (
        "| Model | Key settings | CV macro-F1 (tuning, mean ± std) | Val accuracy | Val macro-F1 "
        "| Val macro precision | Val macro recall | Fit time (s) | Predict time (s) |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = []
    for m in ("m0", *LEARNED_MODEL_IDS):
        if m not in models:
            continue
        r = models[m]
        cv = (
            f"{tuning[m]['best_cv_macro_f1']:.3f} ± {tuning[m]['best_cv_macro_f1_std']:.3f}"
            if m in tuning
            else "—"
        )
        f1 = f"{r['macro_f1']:.3f}"
        if m == "m3" and seed_runs.get("macro_f1"):
            f1 += f" (seeds {seed_runs['mean_macro_f1']:.3f} ± {seed_runs['std_macro_f1']:.3f})"
        rows.append(
            f"| {MODEL_NAMES[m]} | {r['settings']} | {cv} | {r['accuracy']:.3f} | {f1} "
            f"| {r['macro_precision']:.3f} | {r['macro_recall']:.3f} | {r['fit_time_s']:.1f} "
            f"| {r['predict_time_s']:.2f} |"
        )
    return header + "\n".join(rows) + "\n"


def run_comparison(args: argparse.Namespace, splits: Any, tuning: dict[str, Any], out: Path) -> None:
    X_train, y_train = splits.X_train, splits.y_train
    if args.quick:
        X_train, y_train = stratified_subsample(X_train, y_train, 5000)
    X_val, y_val = splits.X_val, splits.y_val

    comp_path = out / "comparison_results.json"
    comparison = read_json(comp_path)
    models: dict[str, Any] = comparison.get("models", {})
    npz_path = out / "predictions_val.npz"
    preds: dict[str, np.ndarray] = dict(np.load(npz_path)) if npz_path.is_file() else {}
    preds["y_val"] = y_val
    preds["val_indices"] = splits.val_indices

    for model_id in ["m0", *args.models]:
        params = params_from_json(tuning[model_id]["best_params"]) if model_id in tuning else {}
        if model_id != "m0" and not params:
            raise SystemExit(f"No tuned parameters for {model_id}; run without --skip-tuning first.")
        log(f"Fitting {model_id} ({MODEL_NAMES[model_id]}) on {len(y_train)} images with {params} ...")
        model, metrics, y_pred, proba = fit_and_evaluate(model_id, params, X_train, y_train, X_val, y_val)
        extras, arrays = model_extras(model_id, model)
        metrics.update(extras)
        metrics["model"] = MODEL_NAMES[model_id]
        metrics["train_images"] = int(len(y_train))
        metrics["evaluated_on"] = f"validation ({len(y_val)} images)"
        models[model_id] = metrics
        preds[f"pred_{model_id}"] = y_pred
        if proba is not None and model_id != "m0":
            preds[f"proba_{model_id}"] = proba
        preds.update(arrays)
        log(
            f"  val accuracy={metrics['accuracy']:.4f} macro-F1={metrics['macro_f1']:.4f} "
            f"fit={metrics['fit_time_s']:.0f}s predict={metrics['predict_time_s']:.1f}s"
        )

    seed_runs = comparison.get("mlp_seed_runs", {})
    if "m3" in args.models:
        params = params_from_json(tuning["m3"]["best_params"])
        scores = []
        for seed in MLP_SEEDS:
            log(f"MLP seed repeat random_state={seed} ...")
            _, metrics, _, _ = fit_and_evaluate("m3", params, X_train, y_train, X_val, y_val, random_state=seed)
            scores.append({"seed": seed, "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
                           "fit_time_s": metrics["fit_time_s"]})
            log(f"  seed {seed}: macro-F1={metrics['macro_f1']:.4f}")
        f1s = np.array([s["macro_f1"] for s in scores])
        seed_runs = {"runs": scores, "macro_f1": f1s.tolist(),
                     "mean_macro_f1": float(f1s.mean()), "std_macro_f1": float(f1s.std(ddof=1))}
        write_json(out / "mlp_seed_runs.json", seed_runs)

    comparison = {
        "protocol": {
            "train": f"{len(y_train)} images from the official training set (80/20 stratified split, seed 42)",
            "evaluation": f"{len(y_val)} validation images, identical indices to results/baseline_results.json",
            "tuning": "GridSearchCV, 3-fold StratifiedKFold, macro-F1, on a stratified subsample of the training partition",
            "test_set": "locked (not used)",
            "quick_mode": bool(args.quick),
        },
        "models": models,
        "mlp_seed_runs": seed_runs,
        "error_analysis": error_analysis(models, preds, y_val),
    }
    write_json(comp_path, comparison)
    np.savez_compressed(npz_path, **preds)
    (out / "comparison_table.md").write_text(comparison_table(models, tuning, seed_runs), encoding="utf-8")
    log(f"Saved comparison to {comp_path}")


def run_final_test(args: argparse.Namespace, splits: Any, tuning: dict[str, Any], out: Path) -> None:
    if not (out / "comparison_results.json").is_file():
        raise SystemExit("Refusing to touch the test set: run the validation comparison first.")
    model_id = args.model
    if model_id not in tuning:
        raise SystemExit(f"No tuned parameters for {model_id}.")
    X_full = np.concatenate([splits.X_train, splits.X_val])
    y_full = np.concatenate([splits.y_train, splits.y_val])
    params = params_from_json(tuning[model_id]["best_params"])
    log(f"FINAL TEST: refitting {model_id} on all {len(y_full)} training images, evaluating on test ...")
    _, metrics, y_pred, _ = fit_and_evaluate(model_id, params, X_full, y_full, splits.X_test, splits.y_test)
    metrics.update(
        model=MODEL_NAMES[model_id],
        params=params,
        train_images=int(len(y_full)),
        evaluated_on=f"official CIFAR-10 test set ({len(splits.y_test)} images), opened once",
        top_confusions=top_confusions(metrics["confusion_matrix"], n=5),
    )
    write_json(out / "final_test_result.json", metrics)
    log(f"  TEST accuracy={metrics['accuracy']:.4f} macro-F1={metrics['macro_f1']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=REPO_ROOT / "cifar-10-python.tar.gz")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Defaults to results/ (or results/quick with --quick)")
    parser.add_argument("--models", nargs="+", choices=LEARNED_MODEL_IDS, default=list(LEARNED_MODEL_IDS))
    parser.add_argument("--quick", action="store_true",
                        help="Smoke test: tune on 2,000 and fit on 5,000 images; writes to results/quick")
    parser.add_argument("--skip-tuning", action="store_true", help="Reuse tuning_results.json")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--final-test", action="store_true",
                        help="Evaluate ONE model on the official test set (use once, at the end)")
    parser.add_argument("--model", choices=LEARNED_MODEL_IDS, help="Model for --final-test")
    args = parser.parse_args()

    out = args.output_dir or (REPO_ROOT / "results" / ("quick" if args.quick else ""))
    out.mkdir(parents=True, exist_ok=True)
    log(f"Loading CIFAR-10 from {args.archive}")
    splits = get_splits(args.archive)

    tuning_path = out / "tuning_results.json"
    if args.final_test:
        if args.quick or not args.model:
            raise SystemExit("--final-test needs --model and cannot be combined with --quick.")
        run_final_test(args, splits, read_json(tuning_path), out)
        return

    if args.skip_tuning:
        tuning = read_json(tuning_path)
    else:
        X_tune, y_tune = stratified_subsample(splits.X_train, splits.y_train, 2000 if args.quick else 10000)
        tuning = tune(args.models, X_tune, y_tune, tuning_path)

    run_comparison(args, splits, tuning, out)

    if not args.no_figures:
        from make_figures import make_all_figures

        fig_dir = REPO_ROOT / "figures" / ("quick" if args.quick else "")
        make_all_figures(out, fig_dir, args.archive)


if __name__ == "__main__":
    main()
