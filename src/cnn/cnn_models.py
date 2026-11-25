from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from cnn_common import keras

layers = keras.layers

INPUT_SHAPE = (32, 32, 3)
N_CLASSES = 10
MAX_SHIFT_PIXELS = 4              # ±4 px = 12.5% of a 32-pixel image (pad-and-crop)
DROPOUT_RATES = (0.2, 0.3, 0.4)   # after blocks 1, 2, 3
WIDTH_MULTIPLIERS = (1, 2, 4)     # w, 2w, 4w filters
BN_MOMENTUM = 0.99                # Keras convention (= 0.01 in PyTorch's convention)
BN_EPSILON = 1e-3


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    description: str
    builder: str                  # "compact" or "mini_vgg"
    width: int = 32
    batch_norm: bool = True
    augment: bool = True
    dropout: bool = True

    def as_dict(self) -> dict:
        return asdict(self)


EXPERIMENTS: dict[str, ExperimentConfig] = {
    "A": ExperimentConfig("A", "Lecture compact CNN (slide 27)", "compact",
                          width=32, batch_norm=False, augment=False, dropout=False),
    "B0": ExperimentConfig("B0", "Plain mini-VGG (no BN, no augmentation, no dropout)", "mini_vgg",
                           batch_norm=False, augment=False, dropout=False),
    "B1": ExperimentConfig("B1", "B0 + BatchNorm", "mini_vgg",
                           batch_norm=True, augment=False, dropout=False),
    "B2": ExperimentConfig("B2", "B1 + augmentation", "mini_vgg",
                           batch_norm=True, augment=True, dropout=False),
    "B3": ExperimentConfig("B3", "B2 + dropout (full model)", "mini_vgg",
                           batch_norm=True, augment=True, dropout=True),
    "B4": ExperimentConfig("B4", "B3 with base width 64", "mini_vgg", width=64,
                           batch_norm=True, augment=True, dropout=True),
}
SELECTION_CANDIDATES = ("B0", "B1", "B2", "B3", "B4")


@keras.saving.register_keras_serializable(package="cnn")
class RandomShift(layers.Layer):
    """Whole-pixel random shift of up to ±max_shift pixels: reflect-pad, then random crop.

    This is the standard CIFAR pad-and-crop augmentation. It replaces
    keras.layers.RandomTranslation, which does a general affine warp and is ~100x slower on the
    PyTorch backend (267 ms per 128-image batch). Each image gets its own vertical and
    horizontal offset, drawn uniformly from {-max_shift, ..., +max_shift}. Padding mirrors
    the image about its border pixels (NumPy "reflect"), so no artificial black borders appear.
    Active only when training=True.
    """

    def __init__(self, max_shift: int = 4, seed: int | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.max_shift = max_shift
        self.seed = seed
        self.seed_generator = keras.random.SeedGenerator(seed)

    @staticmethod
    def _reflect_pad(x, p: int, axis: int):
        ops = keras.ops
        n = x.shape[axis]
        before = ops.flip(ops.take(x, ops.arange(1, p + 1), axis=axis), axis=axis)
        after = ops.flip(ops.take(x, ops.arange(n - p - 1, n - 1), axis=axis), axis=axis)
        return ops.concatenate([before, x, after], axis=axis)

    def call(self, inputs, training=None):
        if not training:
            return inputs
        ops, p = keras.ops, self.max_shift
        h, w, c = inputs.shape[1], inputs.shape[2], inputs.shape[3]
        b = ops.shape(inputs)[0]
        padded = self._reflect_pad(self._reflect_pad(inputs, p, axis=1), p, axis=2)  # (b, h+2p, w+2p, c)
        dy = keras.random.randint((b, 1), 0, 2 * p + 1, seed=self.seed_generator, dtype="int32")
        dx = keras.random.randint((b, 1), 0, 2 * p + 1, seed=self.seed_generator, dtype="int32")
        rows = dy + ops.arange(h, dtype="int32")[None, :]   # (b, h)
        cols = dx + ops.arange(w, dtype="int32")[None, :]   # (b, w)
        out = ops.take_along_axis(padded, ops.broadcast_to(rows[:, :, None, None], (b, h, w + 2 * p, c)), axis=1)
        return ops.take_along_axis(out, ops.broadcast_to(cols[:, None, :, None], (b, h, w, c)), axis=2)

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self) -> dict:
        return {**super().get_config(), "max_shift": self.max_shift, "seed": self.seed}


def augmentation(seed: int) -> keras.Sequential:
    """Training-only augmentation: horizontal flip, then a whole-pixel shift of up to ±4 px.

    Keras random layers only act when training=True, so prediction never sees them.
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed),
            RandomShift(MAX_SHIFT_PIXELS, seed=seed + 1, name="random_shift"),
        ],
        name="augmentation",
    )


def _normalization(mean: np.ndarray, var: np.ndarray) -> layers.Layer:
    """Per-channel standardisation with statistics from the fit images only."""
    return layers.Normalization(axis=-1, mean=mean.tolist(), variance=var.tolist(),
                                name="normalization")


def build_compact_cnn(mean: np.ndarray, var: np.ndarray) -> keras.Model:
    """Slide 27/28 model. Rescaling(1/255) is replaced by Normalization because the data is
    already in [0, 1]; layer defaults (bias, Glorot init) are kept as on the slide."""
    inputs = keras.Input(INPUT_SHAPE)
    x = _normalization(mean, var)(inputs)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(N_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="compact_cnn")


def build_mini_vgg(mean: np.ndarray, var: np.ndarray, width: int = 32, batch_norm: bool = True,
                   augment: bool = True, dropout: bool = True, seed: int = 0) -> keras.Model:
    """Three blocks of [Conv 3x3 -> (BN) -> ReLU] x2 -> MaxPool 2x2 -> (Dropout), then GAP -> softmax."""
    inputs = keras.Input(INPUT_SHAPE)
    x = augmentation(seed)(inputs) if augment else inputs
    x = _normalization(mean, var)(x)
    for block, (mult, rate) in enumerate(zip(WIDTH_MULTIPLIERS, DROPOUT_RATES), start=1):
        filters = width * mult
        for conv in (1, 2):
            x = layers.Conv2D(filters, 3, strides=1, padding="same", use_bias=not batch_norm,
                              kernel_initializer="he_normal", name=f"block{block}_conv{conv}")(x)
            if batch_norm:
                x = layers.BatchNormalization(momentum=BN_MOMENTUM, epsilon=BN_EPSILON,
                                              name=f"block{block}_bn{conv}")(x)
            x = layers.Activation("relu", name=f"block{block}_relu{conv}")(x)
        x = layers.MaxPooling2D(pool_size=2, strides=2, name=f"block{block}_pool")(x)
        if dropout:
            x = layers.Dropout(rate, seed=seed + 10 + block, name=f"block{block}_dropout")(x)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    outputs = layers.Dense(N_CLASSES, activation="softmax", kernel_initializer="glorot_uniform",
                           name="classifier")(x)
    return keras.Model(inputs, outputs, name=f"mini_vgg_w{width}")


def build_model(config: ExperimentConfig, mean: np.ndarray, var: np.ndarray, seed: int) -> keras.Model:
    if config.builder == "compact":
        return build_compact_cnn(mean, var)
    if config.builder == "mini_vgg":
        return build_mini_vgg(mean, var, width=config.width, batch_norm=config.batch_norm,
                              augment=config.augment, dropout=config.dropout, seed=seed)
    raise ValueError(f"Unknown builder {config.builder!r}")


def trainable_parameters(model: keras.Model) -> int:
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))
