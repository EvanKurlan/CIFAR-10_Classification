"""Phase 0: confirm Keras runs on the PyTorch backend with the GPU, and time one epoch.

    python src/cnn/check_gpu.py          # GPU check + GPU timing (about a minute)

Trains the full model (B3) for 3 epochs on the 5,000-image quick subset and reports seconds
per epoch scaled to the 36,000-image fit set (epoch 1 is warm-up and not counted). A
percentage progress line is printed at every stage.
"""

from __future__ import annotations

import time

BENCH_EXPERIMENTS = ("B3",)
BENCH_EPOCHS = 3
FIT_IMAGES = 36_000


def progress(pct: float, message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [{pct:5.1f}%] {message}", flush=True)


def benchmark(start_pct: float, end_pct: float) -> dict[str, float]:
    """Time BENCH_EPOCHS epochs of each benchmark model; returns seconds/epoch on 36k images."""
    span = end_pct - start_pct
    progress(start_pct, "importing Keras / PyTorch (first CUDA import on Windows can take ~30 s)")
    from cnn_common import DEFAULT_ARCHIVE, FULL_SETTINGS, device_summary, keras
    from cnn_data import load_cnn_data
    from cnn_models import EXPERIMENTS, build_model
    from cnn_train import compile_model

    progress(start_pct + 0.10 * span, device_summary())
    progress(start_pct + 0.15 * span, "loading CIFAR-10 and the 5,000-image quick subset")
    data = load_cnn_data(DEFAULT_ARCHIVE, quick=True)
    progress(start_pct + 0.30 * span, f"data ready: {data.summary()}")

    steps_total = len(BENCH_EXPERIMENTS) * BENCH_EPOCHS

    class EpochTimer(keras.callbacks.Callback):
        def __init__(self, name: str, offset: int) -> None:
            super().__init__()
            self.name, self.offset, self.times = name, offset, []

        def on_epoch_begin(self, epoch, logs=None):
            self.start = time.perf_counter()

        def on_epoch_end(self, epoch, logs=None):
            self.times.append(time.perf_counter() - self.start)
            pct = start_pct + span * (0.30 + 0.70 * (self.offset + epoch + 1) / steps_total)
            note = " (warm-up, not counted)" if epoch == 0 else ""
            progress(pct, f"{self.name} epoch {epoch + 1}/{BENCH_EPOCHS}: "
                          f"{self.times[-1]:.1f} s on {len(data.y_fit):,} images{note}")

    out = {}
    for k, name in enumerate(BENCH_EXPERIMENTS):
        progress(start_pct + span * (0.30 + 0.70 * k * BENCH_EPOCHS / steps_total),
                 f"training {name} ({EXPERIMENTS[name].description}) for {BENCH_EPOCHS} epochs")
        keras.utils.set_random_seed(0)
        model = build_model(EXPERIMENTS[name], data.channel_mean, data.channel_var, seed=0)
        compile_model(model, FULL_SETTINGS)
        timer = EpochTimer(name, k * BENCH_EPOCHS)
        model.fit(data.X_fit, data.y_fit, batch_size=FULL_SETTINGS.batch_size, epochs=BENCH_EPOCHS,
                  validation_data=(data.X_es, data.y_es), callbacks=[timer], verbose=0)
        per_epoch = sum(timer.times[1:]) / (len(timer.times) - 1)
        out[name] = per_epoch * FIT_IMAGES / len(data.y_fit)
        keras.backend.clear_session()
    return out


def main() -> None:
    progress(0, "importing torch")
    import torch

    cuda = torch.cuda.is_available()
    progress(2, f"torch {torch.__version__}, CUDA build {torch.version.cuda}, cuda available: {cuda}"
                + (f", device: {torch.cuda.get_device_name(0)}" if cuda else ""))
    if not cuda:
        progress(100, "WARNING: no GPU visible. Check the NVIDIA driver and the cu126 torch wheel.")
        return

    results = benchmark(2, 100)
    progress(100, f"done. Estimated seconds per epoch on the full {FIT_IMAGES:,}-image fit set:")
    for name in BENCH_EXPERIMENTS:
        print(f"    {name:3s} GPU: {results[name]:6.1f} s", flush=True)


if __name__ == "__main__":
    main()
