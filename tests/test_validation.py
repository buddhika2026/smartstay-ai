"""Tests for src.validation — schema and data validation module."""

import pandas as pd
import pytest

from src.validation import (
    check_suspicious_values,
    validate_batch_columns,
    validate_schema,
    validate_target_values,
)
from src.config import REQUIRED_COLUMNS, get_risk_level


def _make_valid_df() -> pd.DataFrame:
    """Create a minimal valid DataFrame with all required columns."""
    data = {
        "Booking_ID": ["B1"],
        "no_of_adults": [2],
        "no_of_children": [0],
        "no_of_weekend_nights": [1],
        "no_of_week_nights": [2],
        "type_of_meal_plan": ["Meal Plan 1"],
        "required_car_parking_space": [0],
        "room_type_reserved": ["Room_Type 1"],
        "lead_time": [100],
        "arrival_year": [2018],
        "arrival_month": [6],
        "arrival_date": [15],
        "market_segment_type": ["Online"],
        "repeated_guest": [0],
        "no_of_previous_cancellations": [0],
        "no_of_previous_bookings_not_canceled": [0],
        "avg_price_per_room": [100.0],
        "no_of_special_requests": [1],
        "booking_status": ["Not_Canceled"],
    }
    return pd.DataFrame(data)


class TestValidateSchema:
    """Schema validation tests."""

    def test_valid_schema(self):
        errors = validate_schema(_make_valid_df())
        assert errors == []

    def test_missing_column(self):
        df = _make_valid_df().drop(columns=["lead_time"])
        errors = validate_schema(df)
        assert any("lead_time" in e for e in errors)

    def test_missing_multiple_columns(self):
        df = _make_valid_df().drop(columns=["lead_time", "avg_price_per_room"])
        errors = validate_schema(df)
        assert len(errors) == 2

    def test_batch_does_not_require_target(self):
        df = _make_valid_df().drop(columns=["booking_status"])
        errors = validate_batch_columns(df)
        assert errors == []

    def test_batch_does_not_require_booking_id(self):
        df = _make_valid_df().drop(columns=["Booking_ID", "booking_status"])
        errors = validate_batch_columns(df)
        assert errors == []


class TestValidateTargetValues:
    """Target value validation."""

    def test_valid_targets(self):
        df = _make_valid_df()
        errors = validate_target_values(df)
        assert errors == []

    def test_invalid_target(self):
        df = _make_valid_df()
        df.loc[0, "booking_status"] = "Unknown_Status"
        errors = validate_target_values(df)
        assert len(errors) == 1
        assert "Unexpected" in errors[0]


class TestSuspiciousValues:
    """Suspicious value detection."""

    def test_no_warnings_for_normal_data(self):
        df = _make_valid_df()
        warnings = check_suspicious_values(df)
        assert warnings == []

    def test_negative_adults(self):
        df = _make_valid_df()
        df.loc[0, "no_of_adults"] = -1
        warnings = check_suspicious_values(df)
        assert any("no_of_adults" in w for w in warnings)

    def test_extreme_lead_time(self):
        df = _make_valid_df()
        df.loc[0, "lead_time"] = 900
        warnings = check_suspicious_values(df)
        assert any("lead_time" in w for w in warnings)

    def test_zero_total_guests(self):
        df = _make_valid_df()
        df.loc[0, "no_of_adults"] = 0
        df.loc[0, "no_of_children"] = 0
        warnings = check_suspicious_values(df)
        assert any("zero" in w.lower() for w in warnings)


class TestRiskLevels:
    """Risk level threshold tests."""

    def test_low_risk(self):
        assert get_risk_level(0.10) == "Low"
        assert get_risk_level(0.34) == "Low"

    def test_medium_risk(self):
        assert get_risk_level(0.35) == "Medium"
        assert get_risk_level(0.50) == "Medium"
        assert get_risk_level(0.64) == "Medium"

    def test_high_risk(self):
        assert get_risk_level(0.65) == "High"
        assert get_risk_level(0.99) == "High"

    def test_boundary_low_medium(self):
        assert get_risk_level(0.35) == "Medium"

    def test_boundary_medium_high(self):
        assert get_risk_level(0.65) == "High"
