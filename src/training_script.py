"""
SmartStay AI — Standalone Training Script.

Run with:
    python3 -m src.training_script

This script loads the dataset, validates, engineers features,
trains all models, tunes the top performers, selects the best,
and exports the production pipeline and all artefacts.
"""

from __future__ import annotations

import logging
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    ARTIFACT_DIR,
    DATASET_PATH,
    MODEL_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    TARGET_MAP,
    TEST_SIZE,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
)
from src.data_loader import load_dataset
from src.evaluation import evaluate_model, plot_class_distribution
from src.features import engineer_features
from src.training import (
    TUNING_GRIDS,
    save_pipeline,
    save_training_artifacts,
    select_best_model,
    train_all_models,
    tune_model,
)
from src.validation import generate_validation_report

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("smartstay.train")


def run_training_pipeline() -> None:
    """Execute the full training pipeline without system exit."""
    start = time.time()

    # ── 1. Load Dataset ──
    logger.info("=" * 60)
    logger.info("STEP 1: Loading dataset")
    logger.info("=" * 60)

    df = load_dataset()
    logger.info("Shape: %s", df.shape)

    # ── 2. Validate ──
    logger.info("=" * 60)
    logger.info("STEP 2: Validating dataset")
    logger.info("=" * 60)

    report = generate_validation_report(df)
    logger.info("Valid: %s", report.is_valid)
    logger.info("Missing values: %s", report.total_missing)
    logger.info("Duplicate rows: %d", report.duplicate_rows)
    logger.info("Target distribution: %s", report.target_distribution)

    if report.schema_errors:
        for err in report.schema_errors:
            logger.error("Schema error: %s", err)
        raise ValueError(f"Schema errors found: {report.schema_errors}")

    if report.suspicious_values:
        for warn in report.suspicious_values:
            logger.warning("Suspicious: %s", warn)

    # ── 3. Clean ──
    logger.info("=" * 60)
    logger.info("STEP 3: Cleaning data")
    logger.info("=" * 60)

    initial_len = len(df)
    df = df.drop_duplicates()
    dropped = initial_len - len(df)
    logger.info("Removed %d duplicate rows (%d → %d)", dropped, initial_len, len(df))

    # ── 4. Encode target ──
    logger.info("Encoding target: %s", TARGET_MAP)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map(TARGET_MAP)

    unmapped = df[TARGET_COLUMN].isna().sum()
    if unmapped:
        logger.error("%d rows have unmapped target values — aborting.", unmapped)
        raise ValueError(f"{unmapped} rows have unmapped target values.")

    y = df[TARGET_COLUMN].astype(int)

    # ── 5. Drop identifier ──
    df = df.drop(columns=["Booking_ID"], errors="ignore")

    # ── 6. Feature engineering ──
    logger.info("=" * 60)
    logger.info("STEP 4: Feature engineering")
    logger.info("=" * 60)

    df = engineer_features(df)
    logger.info("Columns after engineering: %d", df.shape[1])

    # ── 7. Prepare features ──
    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    logger.info("Feature matrix shape: %s", X.shape)

    # ── 8. Train/test split ──
    logger.info("=" * 60)
    logger.info("STEP 5: Train/test split")
    logger.info("=" * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    logger.info("Train: %d, Test: %d", len(X_train), len(X_test))
    logger.info("Train target: %s", y_train.value_counts().to_dict())
    logger.info("Test  target: %s", y_test.value_counts().to_dict())

    # ── 9. Save class distribution ──
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    plot_class_distribution(y)

    # ── 10. Train all models ──
    logger.info("=" * 60)
    logger.info("STEP 6: Training all models")
    logger.info("=" * 60)

    results = train_all_models(X_train, y_train, X_test, y_test)

    # Print comparison
    logger.info("\n--- Model Comparison ---")
    for name, data in results.items():
        m = data["metrics"]
        logger.info(
            "%-35s  Acc=%.4f  F1=%.4f  ROC=%.4f  Time=%.2fs",
            name, m["accuracy"], m["f1"], m.get("roc_auc", 0), m["train_time_s"],
        )

    # ── 11. Select best ──
    logger.info("=" * 60)
    logger.info("STEP 7: Model selection")
    logger.info("=" * 60)

    best_name = select_best_model(results)
    logger.info("Selected: %s", best_name)

    # ── 12. Hyperparameter tuning ──
    logger.info("=" * 60)
    logger.info("STEP 8: Hyperparameter tuning")
    logger.info("=" * 60)

    # Tune the best model and the runner-up (if grid available)
    candidates_to_tune = [best_name]

    # Find runner-up
    scored = {
        k: (
            0.40 * v["metrics"].get("f1", 0)
            + 0.30 * v["metrics"].get("roc_auc", 0)
            + 0.20 * v["metrics"].get("cv_f1_mean", 0)
            + 0.10 * v["metrics"].get("recall", 0)
        )
        for k, v in results.items()
        if k != "DummyClassifier"
    }
    sorted_models = sorted(scored, key=scored.get, reverse=True)
    if len(sorted_models) > 1:
        runner_up = sorted_models[1]
        if runner_up not in candidates_to_tune:
            candidates_to_tune.append(runner_up)

    best_params = None
    best_pipeline = results[best_name]["pipeline"]

    for model_name in candidates_to_tune:
        if model_name in TUNING_GRIDS:
            logger.info("Tuning %s …", model_name)
            tuned_pipeline = tune_model(model_name, X_train, y_train, n_iter=20)

            # Evaluate tuned model
            y_pred_tuned = tuned_pipeline.predict(X_test)
            y_proba_tuned = (
                tuned_pipeline.predict_proba(X_test)[:, 1]
                if hasattr(tuned_pipeline, "predict_proba")
                else None
            )
            tuned_metrics = evaluate_model(y_test, y_pred_tuned, y_proba_tuned)
            logger.info(
                "Tuned %s — F1=%.4f  ROC=%.4f",
                model_name, tuned_metrics["f1"], tuned_metrics.get("roc_auc", 0),
            )

            # Check if tuned version beats original
            orig_f1 = results[model_name]["metrics"]["f1"]
            if tuned_metrics["f1"] >= orig_f1:
                logger.info("Tuned %s improves F1: %.4f → %.4f", model_name, orig_f1, tuned_metrics["f1"])
                if model_name == best_name:
                    best_pipeline = tuned_pipeline
                    # Extract best params
                    classifier = tuned_pipeline.named_steps["classifier"]
                    best_params = classifier.get_params()
                    # Update results
                    results[model_name]["metrics"].update(tuned_metrics)
                    results[model_name]["pipeline"] = tuned_pipeline
            else:
                logger.info("Tuned %s did not improve — keeping original.", model_name)
        else:
            logger.info("No tuning grid for %s — skipping.", model_name)

    # ── 13. Final evaluation ──
    logger.info("=" * 60)
    logger.info("STEP 9: Final evaluation")
    logger.info("=" * 60)

    y_pred_final = best_pipeline.predict(X_test)
    y_proba_final = (
        best_pipeline.predict_proba(X_test)[:, 1]
        if hasattr(best_pipeline, "predict_proba")
        else None
    )

    final_metrics = evaluate_model(y_test, y_pred_final, y_proba_final)
    logger.info("Final metrics: %s", final_metrics)

    # ── 14. Save everything ──
    logger.info("=" * 60)
    logger.info("STEP 10: Saving artefacts")
    logger.info("=" * 60)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_pipeline(best_pipeline)

    save_training_artifacts(
        results=results,
        selected_model=best_name,
        best_params=best_params,
        y_test=y_test,
        y_pred=y_pred_final,
        y_proba=y_proba_final,
        feature_names=feature_cols,
        pipeline=best_pipeline,
    )

    elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE in %.1f seconds", elapsed)
    logger.info("Selected model: %s", best_name)
    logger.info("Pipeline saved to: models/smartstay_pipeline.joblib")
    logger.info("=" * 60)


def main() -> None:
    """CLI entrypoint."""
    try:
        run_training_pipeline()
    except Exception as e:
        logger.error(e)
        sys.exit(1)

if __name__ == "__main__":
    main()
