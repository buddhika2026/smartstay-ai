"""
SmartStay AI — Model Training.

Trains multiple classifiers, performs cross-validation and
hyperparameter tuning, then selects the best production model.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    ARTIFACT_DIR,
    CV_FOLDS,
    CV_RESULTS_PATH,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_DIR,
    PIPELINE_PATH,
    RANDOM_STATE,
)
from src.evaluation import evaluate_model, save_evaluation_artifacts
from src.preprocessing import build_preprocessor

logger = logging.getLogger(__name__)


def get_candidate_models() -> dict[str, Any]:
    """Return a dictionary of model name → unfitted estimator."""
    return {
        "DummyClassifier": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE, solver="lbfgs"
        ),
        "DecisionTreeClassifier": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "GradientBoostingClassifier": GradientBoostingClassifier(
            n_estimators=200, random_state=RANDOM_STATE
        ),
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier(
            max_iter=200, random_state=RANDOM_STATE
        ),
    }


def _build_pipeline(model: Any) -> Pipeline:
    """Wrap a classifier in a preprocessing pipeline."""
    preprocessor = build_preprocessor()
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict]:
    """Train all candidate models and collect evaluation metrics.

    Returns
    -------
    dict
        model_name → {pipeline, metrics, cv_scores, train_time}.
    """
    results: dict[str, dict] = {}
    models = get_candidate_models()

    cv = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )

    for name, model in models.items():
        logger.info("Training %s …", name)
        pipeline = _build_pipeline(model)

        # Fit and time
        t0 = time.time()
        pipeline.fit(X_train, y_train)
        train_time = time.time() - t0

        # Predict + time
        t0 = time.time()
        y_pred = pipeline.predict(X_test)
        predict_time = time.time() - t0

        # Probabilities (not all models support this)
        y_proba = None
        if hasattr(pipeline, "predict_proba"):
            y_proba = pipeline.predict_proba(X_test)[:, 1]

        # Evaluation metrics
        metrics = evaluate_model(y_test, y_pred, y_proba)
        metrics["train_time_s"] = round(train_time, 4)
        metrics["predict_time_s"] = round(predict_time, 4)

        # Cross-validation
        scoring = ["accuracy", "f1", "roc_auc", "precision", "recall"]
        cv_results = cross_validate(
            pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1
        )
        cv_scores = {
            f"cv_{m}_mean": round(float(np.mean(cv_results[f"test_{m}"])), 4)
            for m in scoring
        }
        cv_scores.update(
            {
                f"cv_{m}_std": round(float(np.std(cv_results[f"test_{m}"])), 4)
                for m in scoring
            }
        )

        results[name] = {
            "pipeline": pipeline,
            "metrics": {**metrics, **cv_scores},
            "train_time": train_time,
        }
        logger.info("  %s — F1=%.4f  ROC-AUC=%.4f", name, metrics["f1"], metrics.get("roc_auc", 0))

    return results


def select_best_model(results: dict[str, dict]) -> str:
    """Select the best model prioritising F1, ROC-AUC and CV stability.

    DummyClassifier is excluded from selection.

    Returns
    -------
    str
        Name of the selected model.
    """
    candidates = {k: v for k, v in results.items() if k != "DummyClassifier"}

    def score(name: str) -> float:
        m = candidates[name]["metrics"]
        return (
            0.40 * m.get("f1", 0)
            + 0.30 * m.get("roc_auc", 0)
            + 0.20 * m.get("cv_f1_mean", 0)
            + 0.10 * m.get("recall", 0)
        )

    best = max(candidates, key=score)
    logger.info("Selected model: %s (composite score %.4f)", best, score(best))
    return best


# ──────────────────────────────────────────────
# Hyperparameter Tuning
# ──────────────────────────────────────────────

TUNING_GRIDS: dict[str, dict] = {
    "RandomForestClassifier": {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [10, 20, 30, None],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4],
    },
    "GradientBoostingClassifier": {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "classifier__max_depth": [3, 5, 7],
        "classifier__subsample": [0.8, 0.9, 1.0],
    },
    "HistGradientBoostingClassifier": {
        "classifier__max_iter": [100, 200, 300],
        "classifier__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "classifier__max_depth": [3, 5, 7, None],
        "classifier__min_samples_leaf": [10, 20, 30],
    },
}


def tune_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 20,
) -> Pipeline:
    """Tune a model using RandomizedSearchCV.

    Parameters
    ----------
    model_name : str
        Key into ``get_candidate_models()`` and ``TUNING_GRIDS``.
    X_train, y_train : array-like
        Training data.
    n_iter : int
        Number of random search iterations.

    Returns
    -------
    Pipeline
        Re-fitted pipeline with the best hyperparameters.
    """
    if model_name not in TUNING_GRIDS:
        raise ValueError(f"No tuning grid defined for '{model_name}'.")

    models = get_candidate_models()
    pipeline = _build_pipeline(models[model_name])

    cv = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=TUNING_GRIDS[model_name],
        n_iter=n_iter,
        cv=cv,
        scoring="f1",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
        verbose=0,
    )

    logger.info("Tuning %s with %d iterations …", model_name, n_iter)
    search.fit(X_train, y_train)
    logger.info("Best params: %s  Best F1: %.4f", search.best_params_, search.best_score_)

    return search.best_estimator_


# ──────────────────────────────────────────────
# Save / Export
# ──────────────────────────────────────────────

def save_pipeline(pipeline: Pipeline) -> None:
    """Persist the production pipeline with joblib."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, PIPELINE_PATH, compress=3)
    logger.info("Pipeline saved to %s", PIPELINE_PATH)


def save_training_artifacts(
    results: dict[str, dict],
    selected_model: str,
    best_params: dict | None,
    y_test: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    feature_names: list[str],
    pipeline: Pipeline,
) -> None:
    """Export all training artifacts (metrics, CV, metadata, plots).

    Parameters
    ----------
    results : dict
        Output of ``train_all_models``.
    selected_model : str
        Name of the chosen model.
    best_params : dict or None
        Best hyperparameters after tuning (if any).
    y_test, y_pred, y_proba : array-like
        Test labels, predictions, and predicted probabilities.
    feature_names : list[str]
        Ordered feature names used by the pipeline.
    pipeline : Pipeline
        Fitted production pipeline.
    """
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Model metrics table ──
    rows = []
    for name, data in results.items():
        row = {"model": name, **data["metrics"]}
        rows.append(row)
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(METRICS_PATH, index=False)
    logger.info("Saved model metrics to %s", METRICS_PATH)

    # ── Cross-validation results ──
    cv_cols = [c for c in metrics_df.columns if c.startswith("cv_")]
    if cv_cols:
        cv_df = metrics_df[["model"] + cv_cols]
        cv_df.to_csv(CV_RESULTS_PATH, index=False)
        logger.info("Saved CV results to %s", CV_RESULTS_PATH)

    # ── Evaluation plots & feature importance ──
    save_evaluation_artifacts(
        y_test, y_pred, y_proba, feature_names, pipeline
    )

    # ── Metadata ──
    selected_metrics = results[selected_model]["metrics"]
    metadata = {
        "selected_model": selected_model,
        "model_version": "1.0.0",
        "training_date": datetime.now(timezone.utc).isoformat(),
        "best_params": best_params,
        "test_metrics": selected_metrics,
        "n_models_compared": len(results),
        "cv_folds": CV_FOLDS,
        "random_state": RANDOM_STATE,
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    logger.info("Saved metadata to %s", METADATA_PATH)
