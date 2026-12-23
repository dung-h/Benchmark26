"""The regression procedure of Qonductor: six model families, their parameter grids and the inner-fold scoring."""

from __future__ import annotations

import hashlib
import json
import subprocess
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from threadpoolctl import threadpool_limits

from benchmark26.data import QONDUCTOR_SOURCE

SOURCE_REVISION = "5d1ac8a90cd574a23e7544e1044681641354ff67"
SOURCE_FILE = "src/execution_time/regression_estimator.py"
SOURCE_SHA256 = "d44ab196a56fba444f5cebfe9dee8737ad3b6ab6f39081336a41d5811fdb828a"


def sha_bytes(value: bytes) -> str:
    """Return the SHA-256 hex digest of bytes."""
    return hashlib.sha256(value).hexdigest()


def source_grids_and_models():
    """The model constructors and parameter grids of the pinned Qonductor source."""
    source_blob = (
        subprocess
        .run(
            ["git", "-C", str(QONDUCTOR_SOURCE), "show", f"{SOURCE_REVISION}:{SOURCE_FILE}"],
            check=True,
            capture_output=True,
        )
        .stdout
    )
    if sha_bytes(source_blob) != SOURCE_SHA256:
        raise RuntimeError("pinned_qonductor_source_hash_mismatch")
    return base_models(), source_grids(), source_blob


def fit_one_candidate(family, candidate, x, y, splits, model_templates):
    """Fit one candidate on each inner split and return its inner R^2 scores, status and mean.

    A non-finite prediction marks the candidate as a numeric failure.
    """
    results = []
    for inner_fold, (fit_ids, valid_ids) in splits.items():
        fit_idx = np.asarray([x["id_to_index"][i] for i in fit_ids], dtype=int)
        valid_idx = np.asarray([x["id_to_index"][i] for i in valid_ids], dtype=int)
        estimator = clone(model_templates[family]).set_params(**candidate["raw_params"])
        with threadpool_limits(limits=1):
            estimator.fit(x["matrix"][fit_idx], y[fit_idx])
            prediction = np.asarray(estimator.predict(x["matrix"][valid_idx]), dtype=np.float64)
        if not np.isfinite(prediction).all():
            results.append({"inner_fold": inner_fold, "score": "", "status": "numeric_failure_nonfinite_prediction"})
        else:
            results.append(
                {"inner_fold": inner_fold, "score": float(r2_score(y[valid_idx], prediction)), "status": "scored"}
            )
    status = "scored" if all(r["status"] == "scored" for r in results) else "numeric_failure"
    return {
        "family": family,
        "candidate_index": int(candidate["candidate_index"]),
        "params_json": json.dumps(candidate["raw_params"], sort_keys=True, separators=(",", ":")),
        "status": status,
        "inner": results,
        "mean_inner_r2": (float(np.mean([r["score"] for r in results])) if status == "scored" else ""),
    }


def base_models() -> dict[str, Any]:
    # Same model classes and seeds as upstream RegressionEstimator.
    """Return the six model families with the same classes and seeds as the upstream estimator."""
    return {
        "Extra Trees": ExtraTreesRegressor(n_jobs=1, random_state=0),
        "Random Forest": RandomForestRegressor(n_jobs=1, random_state=0),
        "Gradient Boosting": GradientBoostingRegressor(random_state=0),
        "AdaBoost": AdaBoostRegressor(random_state=0),
        "Histogram Gradient Boosting": HistGradientBoostingRegressor(random_state=0),
        "Polynomial Regression": make_pipeline(PolynomialFeatures(degree=3, include_bias=False), LinearRegression()),
    }


def source_grids() -> dict[str, dict[str, list[Any]]]:
    # Transcribed from Qonductor-SC25/src/execution_time/regression_estimator.py.
    """Return the hyperparameter grid of each model family; the source modes search these grids."""
    return {
        "Extra Trees": {
            "n_estimators": [100, 300, 500, 700],
            "max_depth": [None, 5, 10, 30, 50],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 5, 10, 20, 30],
            "max_features": [None, "sqrt", "log2"],
            "max_leaf_nodes": [None, 10, 30, 50, 70],
            "bootstrap": [True, False],
        },
        "Random Forest": {
            "n_estimators": [100, 300, 500, 700],
            "max_depth": [None, 5, 10, 30, 50],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 5, 10, 20, 30],
            "max_features": [None, "sqrt", "log2"],
            "max_leaf_nodes": [None, 10, 30, 50, 70],
            "bootstrap": [True, False],
        },
        "Gradient Boosting": {
            "learning_rate": [0.001, 0.01, 0.1, 1],
            "n_estimators": [100, 300, 500, 700],
            "subsample": [0.3, 0.5, 0.7, 1.0],
            "max_depth": [None, 5, 10, 30],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 5, 10, 20, 30],
            "max_features": [None, "sqrt", "log2"],
            "max_leaf_nodes": [None, 10, 30, 50, 70],
        },
        "AdaBoost": {
            "n_estimators": [100, 300, 500, 700],
            "learning_rate": [0.001, 0.01, 0.1, 1],
            "loss": ["linear", "square", "exponential"],
        },
        "Histogram Gradient Boosting": {
            "learning_rate": [0.001, 0.01, 0.1, 1],
            "max_iter": [100, 300, 500, 700],
            "max_leaf_nodes": [10, 30, 50, 70],
            "max_depth": [None, 5, 10, 30, 50],
            "min_samples_leaf": [5, 10, 20, 30],
            "l2_regularization": [0, 0.01, 0.1, 1],
        },
        "Polynomial Regression": {"polynomialfeatures__degree": [2, 3, 4]},
    }
