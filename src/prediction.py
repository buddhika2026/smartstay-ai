"""
SmartStay AI — Prediction Utilities.

Loads the saved pipeline and provides a unified prediction interface
for single-row manual prediction and batch DataFrames.
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    PIPELINE_PATH,
    TARGET_MAP,
    get_risk_level,
)
from src.features import engineer_features

logger = logging.getLogger(__name__)

# Reverse target map for display
REVERSE_TARGET_MAP = {v: k for k, v in TARGET_MAP.items()}


def load_pipeline(path: Path | None = None):
    """Load the persisted scikit-learn pipeline.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Fitted pipeline ready for inference.

    Raises
    ------
    FileNotFoundError
        If the pipeline file does not exist.
    """
    pipeline_path = path or PIPELINE_PATH
    if not pipeline_path.exists():
        raise FileNotFoundError(
            f"Trained pipeline not found at '{pipeline_path}'. "
            "Please run the training script first."
        )
    pipeline = joblib.load(pipeline_path)
    logger.info("Pipeline loaded from %s", pipeline_path)
    return pipeline


def predict_single(input_data: dict, pipeline=None) -> dict:
    """Make a prediction for a single booking.

    Parameters
    ----------
    input_data : dict
        Raw feature values (before feature engineering).
    pipeline : Pipeline, optional
        Pre-loaded pipeline; loaded from disk if not provided.

    Returns
    -------
    dict
        Keys: predicted_class, predicted_label, probability, risk_level.
    """
    if pipeline is None:
        pipeline = load_pipeline()

    df = pd.DataFrame([input_data])
    df = engineer_features(df)

    # Ensure column order matches training
    expected_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0 if col in NUMERICAL_FEATURES else "Unknown"

    df = df[expected_cols]

    prediction = int(pipeline.predict(df)[0])
    probability = float(pipeline.predict_proba(df)[0][1])
    risk = get_risk_level(probability)

    return {
        "predicted_class": prediction,
        "predicted_label": REVERSE_TARGET_MAP.get(prediction, "Unknown"),
        "probability": round(probability, 4),
        "risk_level": risk,
    }


def predict_batch(df: pd.DataFrame, pipeline=None) -> pd.DataFrame:
    """Run predictions on a batch DataFrame.

    The original DataFrame is returned with appended prediction columns.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame with required feature columns.
    pipeline : Pipeline, optional
        Pre-loaded pipeline.

    Returns
    -------
    pd.DataFrame
        Original data plus predicted_booking_status, cancellation_probability,
        cancellation_risk columns.
    """
    if pipeline is None:
        pipeline = load_pipeline()

    df_feat = engineer_features(df.copy())

    expected_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    for col in expected_cols:
        if col not in df_feat.columns:
            df_feat[col] = 0 if col in NUMERICAL_FEATURES else "Unknown"

    X = df_feat[expected_cols]

    predictions = pipeline.predict(X)
    probabilities = pipeline.predict_proba(X)[:, 1]

    result = df.copy()
    result["predicted_booking_status"] = [
        REVERSE_TARGET_MAP.get(int(p), "Unknown") for p in predictions
    ]
    result["cancellation_probability"] = np.round(probabilities, 4)
    result["cancellation_risk"] = [get_risk_level(p) for p in probabilities]

    return result
