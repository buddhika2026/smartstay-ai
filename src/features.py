"""
SmartStay AI — Feature Engineering.

All engineered features are created deterministically here so that
training, manual prediction and batch prediction share identical logic.
"""

from __future__ import annotations

import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all engineered features to the DataFrame in place.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing at least the raw input columns.

    Returns
    -------
    pd.DataFrame
        The same DataFrame with additional feature columns appended.
    """
    df = df.copy()

    # Total nights stayed
    df["total_nights"] = df["no_of_weekend_nights"] + df["no_of_week_nights"]

    # Total guests
    df["total_guests"] = df["no_of_adults"] + df["no_of_children"]

    # Previous booking count
    df["previous_booking_count"] = (
        df["no_of_previous_cancellations"]
        + df["no_of_previous_bookings_not_canceled"]
    )

    # Previous cancellation ratio (safe division)
    df["previous_cancellation_ratio"] = df["no_of_previous_cancellations"] / (
        df["previous_booking_count"].replace(0, 1)
    )
    df.loc[df["previous_booking_count"] == 0, "previous_cancellation_ratio"] = 0.0

    # Binary flags
    df["has_children"] = (df["no_of_children"] > 0).astype(int)
    df["has_special_requests"] = (df["no_of_special_requests"] > 0).astype(int)
    df["has_previous_cancellation"] = (
        df["no_of_previous_cancellations"] > 0
    ).astype(int)

    # Arrival quarter
    df["arrival_quarter"] = ((df["arrival_month"] - 1) // 3 + 1).astype(int)

    # Price per guest (safe division)
    safe_guests = df["total_guests"].replace(0, 1)
    df["price_per_guest"] = df["avg_price_per_room"] / safe_guests
    df.loc[df["total_guests"] == 0, "price_per_guest"] = df.loc[
        df["total_guests"] == 0, "avg_price_per_room"
    ]

    # Price per night (safe division)
    safe_nights = df["total_nights"].replace(0, 1)
    df["price_per_night"] = df["avg_price_per_room"] / safe_nights
    df.loc[df["total_nights"] == 0, "price_per_night"] = df.loc[
        df["total_nights"] == 0, "avg_price_per_room"
    ]

    # Long stay flag (>= 5 nights)
    df["long_stay_flag"] = (df["total_nights"] >= 5).astype(int)

    return df
