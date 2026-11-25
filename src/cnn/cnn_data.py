"""CNN view of the Milestone 2 split: images as 32x32x3 arrays plus an early-stopping holdout.

Split (cnn_plan_B_hyperparameters.md §1):
- the Milestone 2 40,000 train / 10,000 validation split (stratified, seed 42) is reused as is;
- a stratified 10% of the 40,000 training images (4,000) becomes the early-stopping ("ES")
  holdout, leaving 36,000 images for fitting;
- the official test set is only loaded by the one-time final test (``load_final_test_data``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

import cnn_common  # noqa: F401  (puts src/ on sys.path)
from cnn_common import ES_FRACTION, SPLIT_SEED
from cifar_baseline import load_dataset
from data import get_splits, stratified_subsample, to_float

QUICK_FIT_SIZE = 5_000
QUICK_ES_SIZE = 1_000


def to_nhwc(flat: np.ndarray) -> np.ndarray:
    """CIFAR stores each image as three colour planes (R, G, B). Return (N, 32, 32, 3).

    A plain reshape(-1, 32, 32, 3) would run without error but scramble the images.
    """
    return np.ascontiguousarray(flat.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))


@dataclass
class CNNData:
    X_fit: np.ndarray
    y_fit: np.ndarray
    X_es: np.ndarray
    y_es: np.ndarray
    X_eval: np.ndarray        # the 10k Milestone 2 validation images, or the test set for --final-test
    y_eval: np.ndarray
    eval_indices: np.ndarray  # indices into the official training set (validation) or test set
    eval_name: str
    channel_mean: np.ndarray  # per-channel statistics of X_fit, for the Normalization layer
    channel_var: np.ndarray

    def summary(self) -> str:
        return (f"fit {len(self.y_fit):,} / early-stop {len(self.y_es):,} / "
                f"{self.eval_name} {len(self.y_eval):,} images")


def _early_stop_split(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return train_test_split(np.arange(len(y)), test_size=ES_FRACTION,
                            random_state=SPLIT_SEED, stratify=y)


def _channel_stats(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=(0, 1, 2), dtype=np.float64)
    var = X.var(axis=(0, 1, 2), dtype=np.float64)
    return mean.astype(np.float32), var.astype(np.float32)


def load_cnn_data(archive: Path, quick: bool = False) -> CNNData:
    """36k fit / 4k ES (from the 40k Milestone 2 training split) and the 10k validation set."""
    splits = get_splits(archive)
    fit_idx, es_idx = _early_stop_split(splits.y_train)
    X_fit, y_fit = splits.X_train[fit_idx], splits.y_train[fit_idx]
    X_es, y_es = splits.X_train[es_idx], splits.y_train[es_idx]
    if quick:
        X_fit, y_fit = stratified_subsample(X_fit, y_fit, QUICK_FIT_SIZE)
        X_es, y_es = stratified_subsample(X_es, y_es, QUICK_ES_SIZE)
    X_fit = to_nhwc(X_fit)
    mean, var = _channel_stats(X_fit)
    return CNNData(
        X_fit=X_fit, y_fit=y_fit,
        X_es=to_nhwc(X_es), y_es=y_es,
        X_eval=to_nhwc(splits.X_val), y_eval=splits.y_val,
        eval_indices=splits.val_indices, eval_name="validation",
        channel_mean=mean, channel_var=var,
    )


def load_final_test_data(archive: Path) -> CNNData:
    """All 50k official training images (45k fit / 5k ES) and the official test set."""
    train_images, train_labels, test_images, test_labels = load_dataset(archive)
    fit_idx, es_idx = _early_stop_split(train_labels)
    X_all = to_float(train_images)
    X_fit = to_nhwc(X_all[fit_idx])
    mean, var = _channel_stats(X_fit)
    return CNNData(
        X_fit=X_fit, y_fit=train_labels[fit_idx],
        X_es=to_nhwc(X_all[es_idx]), y_es=train_labels[es_idx],
        X_eval=to_nhwc(to_float(test_images)), y_eval=test_labels,
        eval_indices=np.arange(len(test_labels)), eval_name="test",
        channel_mean=mean, channel_var=var,
    )
