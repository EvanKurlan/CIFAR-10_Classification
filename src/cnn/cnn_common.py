"""Shared setup for the Plan B CNN code: Keras backend, paths, training settings and logging.

Every CNN module imports keras from here (``from cnn_common import keras``). Keras reads
KERAS_BACKEND once, at import time, so setting it in one place guarantees the PyTorch
backend is used (TensorFlow has no GPU support on native Windows after 2.10).
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras  # noqa: E402
import torch  # noqa: E402

# Input sizes never change, so let cuDNN benchmark its convolution algorithms once and keep the
# fastest. This affects speed only, not the maths (runs are already not bit-for-bit deterministic).
torch.backends.cudnn.benchmark = True

CNN_DIR = Path(__file__).resolve().parent
SRC_DIR = CNN_DIR.parent
REPO_ROOT = SRC_DIR.parent

# The Milestone 2 modules (data, evaluate, cifar_baseline, run_experiments) live in src/.
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from run_experiments import read_json, to_jsonable, write_json  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "cnn"
FIGURES_DIR = REPO_ROOT / "figures" / "cnn"
DEFAULT_ARCHIVE = REPO_ROOT / "cifar-10-python.tar.gz"

SPLIT_SEED = 42          # same seed as the Milestone 2 split
ES_FRACTION = 0.1        # early-stopping holdout, matches the MLP's validation_fraction
NOISE_THRESHOLD = 0.01   # macro-F1 differences below this are treated as noise
REPEAT_SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class TrainSettings:
    """Trainer, optimiser and callback hyperparameters (cnn_plan_B_hyperparameters.md §7-9)."""

    # Optimiser: Adam with Keras defaults, as in the lecture and the MLP.
    learning_rate: float = 1e-3
    beta_1: float = 0.9
    beta_2: float = 0.999
    epsilon: float = 1e-7
    amsgrad: bool = False
    # Training loop.
    batch_size: int = 128
    max_epochs: int = 100
    shuffle: bool = True
    predict_batch_size: int = 512
    # ReduceLROnPlateau on early-stopping holdout loss.
    plateau_monitor: str = "val_loss"
    plateau_factor: float = 0.5
    plateau_patience: int = 5
    plateau_min_lr: float = 1e-5
    plateau_min_delta: float = 1e-4
    plateau_cooldown: int = 0
    # EarlyStopping on early-stopping holdout accuracy.
    es_monitor: str = "val_accuracy"
    es_patience: int = 15
    es_min_delta: float = 0.0
    restore_best_weights: bool = True

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


FULL_SETTINGS = TrainSettings()
QUICK_SETTINGS = TrainSettings(max_epochs=3)

_LOG_FILE: Path | None = None


def set_log_file(path: Path | None) -> None:
    global _LOG_FILE
    _LOG_FILE = path
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)


def log(message: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    if _LOG_FILE is not None:
        with _LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def device_summary() -> str:
    import torch

    if torch.cuda.is_available():
        return f"keras {keras.__version__} / {keras.backend.backend()} backend on GPU ({torch.cuda.get_device_name(0)})"
    return f"keras {keras.__version__} / {keras.backend.backend()} backend on CPU"


__all__ = [
    "keras", "CNN_DIR", "SRC_DIR", "REPO_ROOT", "RESULTS_DIR", "FIGURES_DIR", "DEFAULT_ARCHIVE",
    "SPLIT_SEED", "ES_FRACTION", "NOISE_THRESHOLD", "REPEAT_SEEDS", "TrainSettings",
    "FULL_SETTINGS", "QUICK_SETTINGS", "log", "set_log_file", "device_summary",
    "read_json", "write_json", "to_jsonable",
]
