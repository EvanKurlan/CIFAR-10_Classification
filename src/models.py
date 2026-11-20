"""Model pipelines and hyperparameter grids for the Milestone 2 comparison."""

from __future__ import annotations

from typing import Any

from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_IDS = ("m0", "m1", "m2", "m3")
LEARNED_MODEL_IDS = ("m1", "m2", "m3")

MODEL_NAMES = {
    "m0": "Dummy (most frequent)",
    "m1": "Logistic regression",
    "m2": "PCA → kNN",
    "m3": "MLP",
}

# Grids follow MILESTONE2_PLAN.md §3.1, each extended by one step (C=1e-4, alpha=0.1)
# after the --quick smoke test selected values on the edge of the original grids.
PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "m1": {"logisticregression__C": [0.0001, 0.001, 0.01, 0.1, 1.0]},
    "m2": {
        "pca__n_components": [50, 100, 200],
        "kneighborsclassifier__n_neighbors": [1, 5, 11, 21],
        "kneighborsclassifier__weights": ["uniform", "distance"],
        "kneighborsclassifier__p": [2],
    },
    "m3": {
        "mlpclassifier__hidden_layer_sizes": [(256,), (512, 256)],
        "mlpclassifier__alpha": [1e-4, 1e-3, 1e-2, 1e-1],
    },
}


def build_pipeline(model_id: str, random_state: int = 42, n_jobs: int | None = None) -> Any:
    """Return an unfitted estimator. Learned preprocessing lives inside the pipeline."""
    if model_id == "m0":
        return DummyClassifier(strategy="most_frequent")
    if model_id == "m1":
        # lbfgs with the default multinomial (softmax + cross-entropy) formulation.
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=random_state),
        )
    if model_id == "m2":
        return make_pipeline(
            StandardScaler(),
            PCA(n_components=100, random_state=random_state),
            KNeighborsClassifier(n_jobs=n_jobs),
        )
    if model_id == "m3":
        # MLPClassifier uses a softmax output and cross-entropy loss for multiclass targets.
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                activation="relu",
                solver="adam",
                batch_size=256,
                learning_rate_init=1e-3,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=10,
                max_iter=200,
                random_state=random_state,
            ),
        )
    raise ValueError(f"Unknown model id {model_id!r}")


def describe_settings(model_id: str, model: Any) -> str:
    """Short human-readable summary of the key fitted settings."""
    if model_id == "m0":
        return "strategy=most_frequent"
    assert isinstance(model, Pipeline)
    if model_id == "m1":
        lr = model.named_steps["logisticregression"]
        return f"C={lr.C}, solver={lr.solver}, max_iter={lr.max_iter}"
    if model_id == "m2":
        pca = model.named_steps["pca"]
        knn = model.named_steps["kneighborsclassifier"]
        return f"n_components={pca.n_components}, k={knn.n_neighbors}, weights={knn.weights}, p={knn.p}"
    if model_id == "m3":
        mlp = model.named_steps["mlpclassifier"]
        return (
            f"hidden={mlp.hidden_layer_sizes}, alpha={mlp.alpha}, relu, adam, "
            f"lr={mlp.learning_rate_init}, batch={mlp.batch_size}, early_stopping"
        )
    return ""
