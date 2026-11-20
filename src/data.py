"""Shared data access: the fixed Milestone 2 evaluation split for CIFAR-10."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from cifar_baseline import load_dataset

SPLIT_SEED = 42
VALIDATION_FRACTION = 0.2


@dataclass
class Splits:
    """Development and locked test partitions. Images are flattened float32 in [0, 1]."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    train_indices: np.ndarray
    val_indices: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def to_float(images: np.ndarray) -> np.ndarray:
    """Cast uint8 pixels to float32 in [0, 1]. Fixed rescaling; nothing is learned."""
    return images.astype(np.float32) / 255.0


def get_splits(archive_path: Path) -> Splits:
    """Recreate the exact 40k/10k stratified holdout used by the original baseline.

    The test arrays are returned but must only be used through the --final-test path.
    """
    train_images, train_labels, test_images, test_labels = load_dataset(archive_path)
    train_idx, val_idx = train_test_split(
        np.arange(len(train_labels)),
        test_size=VALIDATION_FRACTION,
        random_state=SPLIT_SEED,
        stratify=train_labels,
    )
    X_all = to_float(train_images)
    return Splits(
        X_train=X_all[train_idx],
        y_train=train_labels[train_idx],
        X_val=X_all[val_idx],
        y_val=train_labels[val_idx],
        train_indices=train_idx,
        val_indices=val_idx,
        X_test=to_float(test_images),
        y_test=test_labels,
    )


def stratified_subsample(
    X: np.ndarray, y: np.ndarray, size: int, seed: int = SPLIT_SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Return a fixed stratified subsample (used for tuning and --quick runs)."""
    if size >= len(y):
        return X, y
    idx, _ = train_test_split(
        np.arange(len(y)), train_size=size, random_state=seed, stratify=y
    )
    return X[idx], y[idx]
