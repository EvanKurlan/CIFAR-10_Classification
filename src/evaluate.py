"""Metric computation shared by every model (MILESTONE2_PLAN.md §2.7)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from cifar_baseline import CLASS_NAMES

LABELS = np.arange(len(CLASS_NAMES))


def metrics_from_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0
    )
    p_c, r_c, f_c, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": float(p_c[i]),
                "recall": float(r_c[i]),
                "f1": float(f_c[i]),
                "support": int(support[i]),
            }
            for i in LABELS
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "class_order": list(CLASS_NAMES),
    }


def evaluate(model: Any, X: np.ndarray, y: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray | None]:
    """Predict on X, time it, and return (metrics, predictions, probabilities or None)."""
    start = time.perf_counter()
    y_pred = model.predict(X)
    predict_time = time.perf_counter() - start
    proba = model.predict_proba(X).astype(np.float32) if hasattr(model, "predict_proba") else None
    metrics = metrics_from_predictions(y, y_pred)
    metrics["predict_time_s"] = float(predict_time)
    return metrics, y_pred, proba


def top_confusions(matrix: list[list[int]], n: int = 5) -> list[dict[str, Any]]:
    """Largest off-diagonal cells (true -> predicted)."""
    cm = np.asarray(matrix)
    row_totals = cm.sum(axis=1)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(off, axis=None)[::-1][:n]
    pairs = []
    for flat in order:
        t, p = np.unravel_index(flat, cm.shape)
        pairs.append(
            {
                "true": CLASS_NAMES[t],
                "predicted": CLASS_NAMES[p],
                "count": int(cm[t, p]),
                "pct_of_true_class": float(cm[t, p] / row_totals[t]) if row_totals[t] else 0.0,
            }
        )
    return pairs
