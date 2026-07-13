"""
SmartStay AI — Data Loading Utilities.

Responsible for reading the raw CSV safely, stripping whitespace
from column names and categorical values, and returning a clean
DataFrame ready for validation.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import DATASET_PATH

logger = logging.getLogger(__name__)


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load the hotel reservations CSV and perform initial cleanup.

    Parameters
    ----------
    path : Path, optional
        Override for the default dataset location.

    Returns
    -------
    pd.DataFrame
        DataFrame with stripped column names and stripped string values.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist.
    ValueError
        If the CSV is empty or cannot be parsed.
    """
    csv_path = path or DATASET_PATH

    # Also try the filename with a space (common when downloaded from Kaggle)
    if not csv_path.exists():
        alt_path = csv_path.parent / "Hotel Reservations.csv"
        if alt_path.exists():
            csv_path = alt_path
        else:
            raise FileNotFoundError(
                f"Dataset not found at '{csv_path}'. "
                f"Place Hotel_Reservations.csv in {csv_path.parent}."
            )

    logger.info("Loading dataset from %s", csv_path)
    df = pd.read_csv(csv_path)

    if df.empty:
        raise ValueError(f"Dataset at '{csv_path}' is empty.")

    # Strip whitespace from column names
    df.columns = df.columns.str.strip()

    # Strip whitespace from all object (string) columns
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        df[col] = df[col].str.strip()

    logger.info("Loaded dataset with shape %s", df.shape)
    return df


def load_uploaded_csv(uploaded_file) -> pd.DataFrame:
    """Parse a Streamlit UploadedFile into a cleaned DataFrame.

    Parameters
    ----------
    uploaded_file : streamlit.runtime.uploaded_file_manager.UploadedFile
        File uploaded via Streamlit's file_uploader widget.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame ready for validation.

    Raises
    ------
    ValueError
        If the file is empty or cannot be parsed as CSV.
    """
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        raise ValueError(f"Could not parse the uploaded file as CSV: {exc}") from exc

    if df.empty:
        raise ValueError("The uploaded CSV file contains no data.")

    df.columns = df.columns.str.strip()

    str_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        df[col] = df[col].str.strip()

    return df
