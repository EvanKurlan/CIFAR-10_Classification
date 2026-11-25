"""Evaluation for the CNNs, built on the unchanged Milestone 2 metric code.

- ``KerasClassifierAdapter`` gives a Keras model the predict / predict_proba interface, so
  ``evaluate.evaluate`` computes exactly the same metrics as for the MLP.
- Calibration (cnn_plan_B_hyperparameters.md §13): temperature scaling fitted on the
  early-stopping holdout by minimising NLL over T in [0.05, 10]; expected calibration error
  with 15 equal-width bins; share of errors with top probability > 0.8 (as for the MLP).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

import cnn_common  # noqa: F401  (puts src/ on sys.path)
from cifar_baseline import CLASS_NAMES
from evaluate import evaluate, metrics_from_predictions, top_confusions
from run_experiments import confidence_summary

ECE_BINS = 15
TEMPERATURE_BOUNDS = (0.05, 10.0)
# The five most confused pairs of the Milestone 2 MLP (validation), tracked across models.
MILESTONE2_PAIRS = (("cat", "dog"), ("automobile", "truck"), ("bird", "deer"),
                    ("airplane", "ship"), ("bird", "cat"))
_EPS = 1e-12


class KerasClassifierAdapter:
    """Wraps a Keras softmax model so evaluate.evaluate() can use it unchanged."""

    def __init__(self, model: Any, batch_size: int) -> None:
        self.model = model
        self.batch_size = batch_size

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(X, batch_size=self.batch_size, verbose=0), dtype=np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


# ------------------------------------------------------------------ calibration
def _scaled_proba(log_proba: np.ndarray, temperature: float) -> np.ndarray:
    """softmax(log p / T). Log-probabilities differ from the logits by a per-row constant,
    so this equals softmax(logits / T)."""
    z = log_proba / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _nll(proba: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(proba[np.arange(len(y)), y] + _EPS).mean())


def fit_temperature(proba: np.ndarray, y: np.ndarray) -> float:
    log_p = np.log(proba.astype(np.float64) + _EPS)
    result = minimize_scalar(lambda t: _nll(_scaled_proba(log_p, t), y),
                             bounds=TEMPERATURE_BOUNDS, method="bounded")
    return float(result.x)


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    return _scaled_proba(np.log(proba.astype(np.float64) + _EPS), temperature).astype(np.float32)


def expected_calibration_error(proba: np.ndarray, y: np.ndarray, n_bins: int = ECE_BINS) -> dict[str, Any]:
    """ECE with equal-width confidence bins; also returns per-bin data for reliability plots."""
    conf = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    ece, per_bin = 0.0, []
    for b in range(n_bins):
        mask = bins == b
        count = int(mask.sum())
        if count:
            acc, mean_conf = float(correct[mask].mean()), float(conf[mask].mean())
            ece += count / len(y) * abs(acc - mean_conf)
        else:
            acc = mean_conf = float("nan")
        per_bin.append({"lower": float(edges[b]), "upper": float(edges[b + 1]),
                        "count": count, "accuracy": acc, "mean_confidence": mean_conf})
    return {"ece": float(ece), "bins": per_bin}


def calibration_report(proba_es: np.ndarray, y_es: np.ndarray,
                       proba_eval: np.ndarray, y_eval: np.ndarray) -> dict[str, Any]:
    """Fit T on the ES holdout and report calibration on the evaluation set before and after."""
    temperature = fit_temperature(proba_es, y_es)
    scaled = apply_temperature(proba_eval, temperature)
    pred = proba_eval.argmax(axis=1)  # temperature scaling never changes the predicted class
    before = expected_calibration_error(proba_eval, y_eval)
    after = expected_calibration_error(scaled, y_eval)
    return {
        "temperature": temperature,
        "temperature_fitted_on": "early-stopping holdout",
        "ece_bins": ECE_BINS,
        "before": {"ece": before["ece"], "nll": _nll(proba_eval, y_eval),
                   **confidence_summary(y_eval, pred, proba_eval), "reliability": before["bins"]},
        "after": {"ece": after["ece"], "nll": _nll(scaled, y_eval),
                  **confidence_summary(y_eval, pred, scaled), "reliability": after["bins"]},
    }


# ------------------------------------------------------------------ error analysis
def symmetric_pairs(confusion: list[list[int]], n: int = 5) -> list[dict[str, Any]]:
    """Most confused class pairs, counting both directions (as in Milestone 2)."""
    cm = np.asarray(confusion)
    sym = cm + cm.T
    np.fill_diagonal(sym, 0)
    iu = np.triu_indices_from(sym, k=1)
    order = np.argsort(sym[iu])[::-1][:n]
    return [{"pair": f"{CLASS_NAMES[iu[0][k]]} <-> {CLASS_NAMES[iu[1][k]]}",
             "total_confusions": int(sym[iu[0][k], iu[1][k]])} for k in order]


def milestone2_pair_counts(confusion: list[list[int]]) -> dict[str, int]:
    cm = np.asarray(confusion)
    out = {}
    for a, b in MILESTONE2_PAIRS:
        i, j = CLASS_NAMES.index(a), CLASS_NAMES.index(b)
        out[f"{a} <-> {b}"] = int(cm[i, j] + cm[j, i])
    return out


def evaluate_run(model: Any, data: Any, predict_batch_size: int) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Full evaluation of a trained model: ES-holdout metrics (used for selection), evaluation-set
    metrics via evaluate.evaluate, error analysis and calibration. Returns (record, arrays)."""
    adapter = KerasClassifierAdapter(model, predict_batch_size)
    proba_es = adapter.predict_proba(data.X_es)
    es_metrics = metrics_from_predictions(data.y_es, proba_es.argmax(axis=1))
    metrics, pred, proba = evaluate(adapter, data.X_eval, data.y_eval)
    record = {
        "early_stop_holdout": {"accuracy": es_metrics["accuracy"], "macro_f1": es_metrics["macro_f1"]},
        data.eval_name: metrics,
        "error_analysis": {
            "top_confusions": top_confusions(metrics["confusion_matrix"], n=5),
            "symmetric_pairs": symmetric_pairs(metrics["confusion_matrix"]),
            "milestone2_pairs": milestone2_pair_counts(metrics["confusion_matrix"]),
        },
        "calibration": calibration_report(proba_es, data.y_es, proba, data.y_eval),
    }
    return record, {"pred": pred.astype(np.int64), "proba": proba}
