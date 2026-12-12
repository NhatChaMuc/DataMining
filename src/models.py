from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor


def make_anomaly_model(
    name: str,
    random_state: int = 42,
    **kwargs: Any,
) -> Any:
    """Create an anomaly detector with a common interface."""
    name = name.lower()
    if name == "isolation_forest":
        params = {
            "n_estimators": 200,
            "contamination": "auto",
            "n_jobs": -1,
            "random_state": random_state,
        }
        params.update(kwargs)
        return IsolationForest(**params)
    if name == "lof":
        params = {"n_neighbors": 20, "novelty": True, "n_jobs": -1}
        params.update(kwargs)
        return LocalOutlierFactor(**params)
    raise ValueError(f"Unsupported anomaly model: {name}")


def make_supervised_model(
    name: str,
    random_state: int = 42,
    **kwargs: Any,
) -> Any:
    """Create a supervised classifier with imbalance-aware defaults."""
    name = name.lower()
    if name == "random_forest":
        params = {
            "n_estimators": 300,
            "class_weight": "balanced_subsample",
            "n_jobs": -1,
            "random_state": random_state,
        }
        params.update(kwargs)
        return RandomForestClassifier(**params)
    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as error:
            raise ImportError("Install lightgbm to use the LightGBM model") from error

        params = {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "class_weight": "balanced",
            "n_jobs": -1,
            "random_state": random_state,
            "verbosity": -1,
        }
        params.update(kwargs)
        return LGBMClassifier(**params)
    raise ValueError(f"Unsupported supervised model: {name}")


def anomaly_scores(model: Any, features: Any) -> np.ndarray:
    """Convert model outputs to scores where larger means more anomalous."""
    if hasattr(model, "decision_function"):
        return -np.asarray(model.decision_function(features))
    if hasattr(model, "score_samples"):
        return -np.asarray(model.score_samples(features))
    raise TypeError("Model does not expose decision_function or score_samples")

