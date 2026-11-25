from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from cnn_common import TrainSettings, keras, log
from cnn_data import CNNData
from cnn_models import ExperimentConfig, build_model, trainable_parameters


class LearningRateLogger(keras.callbacks.Callback):
    """Records the optimiser's learning rate used in each epoch."""

    def __init__(self) -> None:
        super().__init__()
        self.rates: list[float] = []

    def on_epoch_begin(self, epoch: int, logs: dict | None = None) -> None:
        self.rates.append(float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate)))


class EpochProgress(keras.callbacks.Callback):
    """One compact progress line per epoch (replaces Keras's own verbose output)."""

    def __init__(self, label: str, max_epochs: int) -> None:
        super().__init__()
        self.label, self.max_epochs = label, max_epochs
        self.best, self.best_epoch, self.start = -1.0, 0, 0.0

    def on_epoch_begin(self, epoch: int, logs: dict | None = None) -> None:
        self.start = time.perf_counter()

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        logs = logs or {}
        acc = logs.get("val_accuracy", float("nan"))
        if acc > self.best:
            self.best, self.best_epoch = acc, epoch + 1
        lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
        log(f"{self.label} epoch {epoch + 1:3d} (max {self.max_epochs}) ({time.perf_counter() - self.start:4.1f}s) | "
            f"train loss {logs.get('loss', float('nan')):.3f} acc {logs.get('accuracy', float('nan')):.3f} | "
            f"holdout loss {logs.get('val_loss', float('nan')):.3f} acc {acc:.3f} | lr {lr:.1e} | "
            f"best {self.best:.3f} @ epoch {self.best_epoch}")


def compile_model(model: keras.Model, s: TrainSettings) -> None:
    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=s.learning_rate, beta_1=s.beta_1, beta_2=s.beta_2,
            epsilon=s.epsilon, amsgrad=s.amsgrad,
        ),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=["accuracy"],
    )


def make_callbacks(s: TrainSettings) -> tuple[list[keras.callbacks.Callback], LearningRateLogger,
                                              keras.callbacks.EarlyStopping]:
    lr_logger = LearningRateLogger()
    early_stopping = keras.callbacks.EarlyStopping(
        monitor=s.es_monitor, mode="max", patience=s.es_patience,
        min_delta=s.es_min_delta, restore_best_weights=s.restore_best_weights, verbose=1,
    )
    plateau = keras.callbacks.ReduceLROnPlateau(
        monitor=s.plateau_monitor, mode="min", factor=s.plateau_factor, patience=s.plateau_patience,
        min_lr=s.plateau_min_lr, min_delta=s.plateau_min_delta, cooldown=s.plateau_cooldown, verbose=1,
    )
    return [lr_logger, plateau, early_stopping], lr_logger, early_stopping


def train_experiment(config: ExperimentConfig, data: CNNData, seed: int, s: TrainSettings,
                     model_path: Path | None = None, progress_label: str = "") -> tuple[keras.Model, dict[str, Any]]:
    """Build, compile and fit one experiment. Returns the model (best weights) and a training record."""
    keras.utils.set_random_seed(seed)
    model = build_model(config, data.channel_mean, data.channel_var, seed)
    compile_model(model, s)
    callbacks, lr_logger, early_stopping = make_callbacks(s)
    callbacks.append(EpochProgress(progress_label or f"{config.name} s{seed}", s.max_epochs))
    n_params = trainable_parameters(model)
    log(f"{config.name} seed {seed}: {config.description}; {n_params:,} trainable parameters; "
        f"{data.summary()}")

    start = time.perf_counter()
    history = model.fit(
        data.X_fit, data.y_fit,
        batch_size=s.batch_size, epochs=s.max_epochs, shuffle=s.shuffle,
        validation_data=(data.X_es, data.y_es), callbacks=callbacks, verbose=0,
    )
    fit_time = time.perf_counter() - start

    hist = {k: [float(v) for v in values] for k, values in history.history.items()}
    hist["learning_rate"] = lr_logger.rates[: len(hist["loss"])]
    epochs_run = len(hist["loss"])
    # EarlyStopping keeps the first epoch with the highest holdout accuracy (strict improvement).
    best_epoch = int(np.argmax(hist["val_accuracy"])) + 1
    # Keras only restores the best weights when early stopping fires; if training reached
    # max_epochs instead, restore them explicitly so every run ends on its best holdout epoch.
    if s.restore_best_weights and early_stopping.best_weights is not None:
        model.set_weights(early_stopping.best_weights)

    if model_path is not None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(model_path)

    record = {
        "experiment": config.name,
        "description": config.description,
        "config": config.as_dict(),
        "seed": seed,
        "train_settings": s.as_dict(),
        "trainable_parameters": n_params,
        "fit_images": int(len(data.y_fit)),
        "early_stop_images": int(len(data.y_es)),
        "fit_time_s": float(fit_time),
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "seconds_per_epoch": float(fit_time / epochs_run),
        "stopped_early": bool(early_stopping.stopped_epoch > 0),
        "history": hist,
        "model_file": str(model_path.name) if model_path is not None else None,
    }
    log(f"  {config.name} seed {seed}: {epochs_run} epochs in {fit_time:.0f}s "
        f"(best epoch {best_epoch}, holdout acc {max(hist['val_accuracy']):.4f})")
    return model, record
