"""Tests for src.prediction — prediction utility module."""

import pandas as pd
import pytest

from src.config import PIPELINE_PATH


def _make_input_dict(**overrides) -> dict:
    """Return a valid single-prediction input dictionary."""
    defaults = {
        "no_of_adults": 2,
        "no_of_children": 0,
        "no_of_weekend_nights": 1,
        "no_of_week_nights": 2,
        "type_of_meal_plan": "Meal Plan 1",
        "required_car_parking_space": 0,
        "room_type_reserved": "Room_Type 1",
        "lead_time": 100,
        "arrival_year": 2018,
        "arrival_month": 6,
        "arrival_date": 15,
        "market_segment_type": "Online",
        "repeated_guest": 0,
        "no_of_previous_cancellations": 0,
        "no_of_previous_bookings_not_canceled": 0,
        "avg_price_per_room": 100.0,
        "no_of_special_requests": 1,
    }
    defaults.update(overrides)
    return defaults


class TestPredictSingle:
    """Tests for single-row predictions (require trained model)."""

    @pytest.mark.skipif(
        not PIPELINE_PATH.exists(),
        reason="Trained pipeline not available — run training first.",
    )
    def test_predict_returns_required_keys(self):
        from src.prediction import predict_single

        result = predict_single(_make_input_dict())
        assert "predicted_class" in result
        assert "predicted_label" in result
        assert "probability" in result
        assert "risk_level" in result

    @pytest.mark.skipif(
        not PIPELINE_PATH.exists(),
        reason="Trained pipeline not available — run training first.",
    )
    def test_probability_range(self):
        from src.prediction import predict_single

        result = predict_single(_make_input_dict())
        assert 0.0 <= result["probability"] <= 1.0

    @pytest.mark.skipif(
        not PIPELINE_PATH.exists(),
        reason="Trained pipeline not available — run training first.",
    )
    def test_predicted_label_valid(self):
        from src.prediction import predict_single

        result = predict_single(_make_input_dict())
        assert result["predicted_label"] in ("Canceled", "Not_Canceled")

    @pytest.mark.skipif(
        not PIPELINE_PATH.exists(),
        reason="Trained pipeline not available — run training first.",
    )
    def test_risk_level_valid(self):
        from src.prediction import predict_single

        result = predict_single(_make_input_dict())
        assert result["risk_level"] in ("Low", "Medium", "High")

    @pytest.mark.skipif(
        not PIPELINE_PATH.exists(),
        reason="Trained pipeline not available — run training first.",
    )
    def test_unknown_category_handled(self):
        """Pipeline should handle unseen categorical values gracefully."""
        from src.prediction import predict_single

        result = predict_single(_make_input_dict(
            type_of_meal_plan="Never_Seen_Before",
            market_segment_type="Alien_Segment",
        ))
        assert "predicted_class" in result

    @pytest.mark.skipif(
        not PIPELINE_PATH.exists(),
        reason="Trained pipeline not available — run training first.",
    )
    def test_batch_prediction(self):
        from src.prediction import predict_batch

        df = pd.DataFrame([_make_input_dict(), _make_input_dict(lead_time=300)])
        result = predict_batch(df)
        assert "predicted_booking_status" in result.columns
        assert "cancellation_probability" in result.columns
        assert "cancellation_risk" in result.columns
        assert len(result) == 2


class TestPredictionWithoutModel:
    """Tests that run regardless of whether a model is available."""

    def test_missing_pipeline_raises(self):
        from pathlib import Path
        from src.prediction import load_pipeline

        with pytest.raises(FileNotFoundError):
            load_pipeline(Path("/nonexistent/path/model.joblib"))
