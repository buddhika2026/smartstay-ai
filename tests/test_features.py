"""Tests for src.features — feature engineering module."""

import pandas as pd
import pytest

from src.features import engineer_features


def _make_sample_row(**overrides) -> pd.DataFrame:
    """Create a single-row DataFrame with sensible defaults."""
    defaults = {
        "no_of_adults": 2,
        "no_of_children": 1,
        "no_of_weekend_nights": 1,
        "no_of_week_nights": 3,
        "type_of_meal_plan": "Meal Plan 1",
        "required_car_parking_space": 0,
        "room_type_reserved": "Room_Type 1",
        "lead_time": 100,
        "arrival_year": 2018,
        "arrival_month": 6,
        "arrival_date": 15,
        "market_segment_type": "Online",
        "repeated_guest": 0,
        "no_of_previous_cancellations": 1,
        "no_of_previous_bookings_not_canceled": 4,
        "avg_price_per_room": 120.0,
        "no_of_special_requests": 2,
    }
    defaults.update(overrides)
    return pd.DataFrame([defaults])


class TestEngineerFeatures:
    """Verify all engineered features are correct and edge-safe."""

    def test_total_nights(self):
        df = engineer_features(_make_sample_row(no_of_weekend_nights=2, no_of_week_nights=3))
        assert df["total_nights"].iloc[0] == 5

    def test_total_guests(self):
        df = engineer_features(_make_sample_row(no_of_adults=2, no_of_children=1))
        assert df["total_guests"].iloc[0] == 3

    def test_previous_booking_count(self):
        df = engineer_features(
            _make_sample_row(no_of_previous_cancellations=2, no_of_previous_bookings_not_canceled=3)
        )
        assert df["previous_booking_count"].iloc[0] == 5

    def test_previous_cancellation_ratio(self):
        df = engineer_features(
            _make_sample_row(no_of_previous_cancellations=2, no_of_previous_bookings_not_canceled=3)
        )
        assert abs(df["previous_cancellation_ratio"].iloc[0] - 0.4) < 1e-9

    def test_previous_cancellation_ratio_zero_bookings(self):
        """Zero previous bookings should give ratio = 0, not division error."""
        df = engineer_features(
            _make_sample_row(no_of_previous_cancellations=0, no_of_previous_bookings_not_canceled=0)
        )
        assert df["previous_cancellation_ratio"].iloc[0] == 0.0

    def test_has_children_true(self):
        df = engineer_features(_make_sample_row(no_of_children=2))
        assert df["has_children"].iloc[0] == 1

    def test_has_children_false(self):
        df = engineer_features(_make_sample_row(no_of_children=0))
        assert df["has_children"].iloc[0] == 0

    def test_has_special_requests(self):
        df = engineer_features(_make_sample_row(no_of_special_requests=3))
        assert df["has_special_requests"].iloc[0] == 1

    def test_has_previous_cancellation(self):
        df = engineer_features(_make_sample_row(no_of_previous_cancellations=1))
        assert df["has_previous_cancellation"].iloc[0] == 1

    def test_arrival_quarter(self):
        for month, expected_q in [(1, 1), (3, 1), (4, 2), (6, 2), (7, 3), (9, 3), (10, 4), (12, 4)]:
            df = engineer_features(_make_sample_row(arrival_month=month))
            assert df["arrival_quarter"].iloc[0] == expected_q, f"Month {month} → Q{expected_q}"

    def test_price_per_guest(self):
        df = engineer_features(
            _make_sample_row(avg_price_per_room=150, no_of_adults=2, no_of_children=1)
        )
        assert abs(df["price_per_guest"].iloc[0] - 50.0) < 1e-9

    def test_price_per_guest_zero_guests(self):
        """Zero guests should use the full room price, not crash."""
        df = engineer_features(
            _make_sample_row(avg_price_per_room=100, no_of_adults=0, no_of_children=0)
        )
        assert df["price_per_guest"].iloc[0] == 100.0

    def test_price_per_night(self):
        df = engineer_features(
            _make_sample_row(avg_price_per_room=200, no_of_weekend_nights=1, no_of_week_nights=3)
        )
        assert abs(df["price_per_night"].iloc[0] - 50.0) < 1e-9

    def test_price_per_night_zero_nights(self):
        """Zero nights should use the full room price, not crash."""
        df = engineer_features(
            _make_sample_row(avg_price_per_room=100, no_of_weekend_nights=0, no_of_week_nights=0)
        )
        assert df["price_per_night"].iloc[0] == 100.0

    def test_long_stay_flag_true(self):
        df = engineer_features(
            _make_sample_row(no_of_weekend_nights=2, no_of_week_nights=3)
        )
        assert df["long_stay_flag"].iloc[0] == 1

    def test_long_stay_flag_false(self):
        df = engineer_features(
            _make_sample_row(no_of_weekend_nights=1, no_of_week_nights=2)
        )
        assert df["long_stay_flag"].iloc[0] == 0

    def test_all_engineered_columns_present(self):
        df = engineer_features(_make_sample_row())
        expected = [
            "total_nights", "total_guests", "previous_booking_count",
            "previous_cancellation_ratio", "has_children", "has_special_requests",
            "has_previous_cancellation", "arrival_quarter", "price_per_guest",
            "price_per_night", "long_stay_flag",
        ]
        for col in expected:
            assert col in df.columns, f"Missing engineered column: {col}"
