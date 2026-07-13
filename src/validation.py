"""
SmartStay AI — Schema & Data Validation.

Validates that a DataFrame conforms to the expected schema,
checks for data quality issues, and produces a summary report.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from src.config import REQUIRED_COLUMNS, TARGET_COLUMN, TARGET_VALUES

logger = logging.getLogger(__name__)


@dataclass
class ValidationReport:
    """Container for dataset validation results."""

    shape: tuple[int, int] = (0, 0)
    dtypes: dict[str, str] = field(default_factory=dict)
    missing_values: dict[str, int] = field(default_factory=dict)
    total_missing: int = 0
    duplicate_rows: int = 0
    target_distribution: dict[str, int] = field(default_factory=dict)
    suspicious_values: list[str] = field(default_factory=list)
    schema_errors: list[str] = field(default_factory=list)
    is_valid: bool = True


def validate_schema(df: pd.DataFrame, require_target: bool = True) -> list[str]:
    """Check that all required columns exist.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    require_target : bool
        Whether the target column is mandatory (False for batch prediction).

    Returns
    -------
    list[str]
        List of error messages (empty if valid).
    """
    errors: list[str] = []
    columns_to_check = list(REQUIRED_COLUMNS)

    if not require_target and TARGET_COLUMN in columns_to_check:
        columns_to_check.remove(TARGET_COLUMN)

    # Also remove Booking_ID as optional for prediction inputs
    if not require_target and "Booking_ID" in columns_to_check:
        columns_to_check.remove("Booking_ID")

    existing = set(df.columns)
    for col in columns_to_check:
        if col not in existing:
            errors.append(f"Missing required column: '{col}'")

    return errors


def validate_target_values(df: pd.DataFrame) -> list[str]:
    """Ensure the target column contains only expected values.

    Returns
    -------
    list[str]
        Error messages for unexpected target values.
    """
    errors: list[str] = []
    if TARGET_COLUMN not in df.columns:
        return errors

    unique_vals = set(df[TARGET_COLUMN].dropna().unique())
    unexpected = unique_vals - TARGET_VALUES
    if unexpected:
        errors.append(
            f"Unexpected target values: {unexpected}. "
            f"Expected: {TARGET_VALUES}"
        )
    return errors


def check_suspicious_values(df: pd.DataFrame) -> list[str]:
    """Flag values that look implausible but are not necessarily errors.

    Returns
    -------
    list[str]
        Human-readable warnings.
    """
    warnings: list[str] = []

    numeric_checks = {
        "no_of_adults": (0, 20),
        "no_of_children": (0, 10),
        "no_of_weekend_nights": (0, 14),
        "no_of_week_nights": (0, 30),
        "lead_time": (0, 800),
        "avg_price_per_room": (0, 5000),
        "arrival_month": (1, 12),
        "arrival_date": (1, 31),
    }

    for col, (lo, hi) in numeric_checks.items():
        if col not in df.columns:
            continue
        below = (df[col] < lo).sum()
        above = (df[col] > hi).sum()
        if below:
            warnings.append(f"{col}: {below} values below {lo}")
        if above:
            warnings.append(f"{col}: {above} values above {hi}")

    # Zero total guests
    if {"no_of_adults", "no_of_children"}.issubset(df.columns):
        zero_guests = ((df["no_of_adults"] + df["no_of_children"]) == 0).sum()
        if zero_guests:
            warnings.append(f"Total guests is zero for {zero_guests} rows")

    return warnings


def generate_validation_report(df: pd.DataFrame) -> ValidationReport:
    """Produce a comprehensive validation report for a dataset.

    Parameters
    ----------
    df : pd.DataFrame
        The loaded dataset.

    Returns
    -------
    ValidationReport
        Structured report.
    """
    report = ValidationReport()
    report.shape = df.shape
    report.dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    # Missing values
    missing = df.isnull().sum()
    report.missing_values = missing[missing > 0].to_dict()
    report.total_missing = int(missing.sum())

    # Duplicates
    report.duplicate_rows = int(df.duplicated().sum())

    # Target distribution
    if TARGET_COLUMN in df.columns:
        report.target_distribution = (
            df[TARGET_COLUMN].value_counts().to_dict()
        )

    # Schema
    report.schema_errors = validate_schema(df) + validate_target_values(df)
    report.suspicious_values = check_suspicious_values(df)

    if report.schema_errors:
        report.is_valid = False

    logger.info("Validation complete — valid=%s", report.is_valid)
    return report


def validate_batch_columns(df: pd.DataFrame) -> list[str]:
    """Validate that a batch-prediction DataFrame has required feature columns.

    Does not require Booking_ID or booking_status.

    Returns
    -------
    list[str]
        List of error messages (empty if valid).
    """
    return validate_schema(df, require_target=False)
