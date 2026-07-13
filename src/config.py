"""
SmartStay AI — Central Configuration.

All paths, thresholds, feature definitions, model parameters and
constants live here so nothing is hard-coded elsewhere.
"""

from pathlib import Path

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

DATASET_PATH = DATA_DIR / "Hotel_Reservations.csv"
PIPELINE_PATH = MODEL_DIR / "smartstay_pipeline.joblib"

METRICS_PATH = ARTIFACT_DIR / "model_metrics.csv"
CV_RESULTS_PATH = ARTIFACT_DIR / "cross_validation_results.csv"
FEATURE_IMPORTANCE_PATH = ARTIFACT_DIR / "feature_importance.csv"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
CONFUSION_MATRIX_PATH = ARTIFACT_DIR / "confusion_matrix.png"
ROC_CURVE_PATH = ARTIFACT_DIR / "roc_curve.png"
PR_CURVE_PATH = ARTIFACT_DIR / "precision_recall_curve.png"
CLASS_DIST_PATH = ARTIFACT_DIR / "class_distribution.png"

# ──────────────────────────────────────────────
# Dataset schema
# ──────────────────────────────────────────────
REQUIRED_COLUMNS = [
    "Booking_ID",
    "no_of_adults",
    "no_of_children",
    "no_of_weekend_nights",
    "no_of_week_nights",
    "type_of_meal_plan",
    "required_car_parking_space",
    "room_type_reserved",
    "lead_time",
    "arrival_year",
    "arrival_month",
    "arrival_date",
    "market_segment_type",
    "repeated_guest",
    "no_of_previous_cancellations",
    "no_of_previous_bookings_not_canceled",
    "avg_price_per_room",
    "no_of_special_requests",
    "booking_status",
]

TARGET_COLUMN = "booking_status"
TARGET_VALUES = {"Canceled", "Not_Canceled"}
TARGET_MAP = {"Not_Canceled": 0, "Canceled": 1}
ID_COLUMN = "Booking_ID"

# ──────────────────────────────────────────────
# Feature lists  (must match feature engineering)
# ──────────────────────────────────────────────
ENGINEERED_FEATURES = [
    "total_nights",
    "total_guests",
    "previous_booking_count",
    "previous_cancellation_ratio",
    "has_children",
    "has_special_requests",
    "has_previous_cancellation",
    "arrival_quarter",
    "price_per_guest",
    "price_per_night",
    "long_stay_flag",
]

NUMERICAL_FEATURES = [
    "no_of_adults",
    "no_of_children",
    "no_of_weekend_nights",
    "no_of_week_nights",
    "required_car_parking_space",
    "lead_time",
    "arrival_year",
    "arrival_month",
    "arrival_date",
    "repeated_guest",
    "no_of_previous_cancellations",
    "no_of_previous_bookings_not_canceled",
    "avg_price_per_room",
    "no_of_special_requests",
    # engineered
    "total_nights",
    "total_guests",
    "previous_booking_count",
    "previous_cancellation_ratio",
    "has_children",
    "has_special_requests",
    "has_previous_cancellation",
    "arrival_quarter",
    "price_per_guest",
    "price_per_night",
    "long_stay_flag",
]

CATEGORICAL_FEATURES = [
    "type_of_meal_plan",
    "room_type_reserved",
    "market_segment_type",
]

# Columns to drop before modelling
DROP_COLUMNS = [ID_COLUMN, TARGET_COLUMN]

# ──────────────────────────────────────────────
# Risk-level thresholds
# ──────────────────────────────────────────────
RISK_LOW_THRESHOLD = 0.35
RISK_HIGH_THRESHOLD = 0.65


def get_risk_level(probability: float) -> str:
    """Return a human-readable risk label for a cancellation probability."""
    if probability < RISK_LOW_THRESHOLD:
        return "Low"
    elif probability < RISK_HIGH_THRESHOLD:
        return "Medium"
    return "High"


# ──────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# ──────────────────────────────────────────────
# Streamlit UI labels  (raw name → display name)
# ──────────────────────────────────────────────
COLUMN_LABELS = {
    "no_of_adults": "Number of Adults",
    "no_of_children": "Number of Children",
    "no_of_weekend_nights": "Weekend Nights",
    "no_of_week_nights": "Week Nights",
    "type_of_meal_plan": "Meal Plan",
    "required_car_parking_space": "Car Parking Space",
    "room_type_reserved": "Room Type",
    "lead_time": "Lead Time (days)",
    "arrival_year": "Arrival Year",
    "arrival_month": "Arrival Month",
    "arrival_date": "Arrival Day",
    "market_segment_type": "Market Segment",
    "repeated_guest": "Repeated Guest",
    "no_of_previous_cancellations": "Previous Cancellations",
    "no_of_previous_bookings_not_canceled": "Previous Non-Cancelled Bookings",
    "avg_price_per_room": "Average Room Price (€)",
    "no_of_special_requests": "Special Requests",
    "booking_status": "Booking Status",
}

# ──────────────────────────────────────────────
# Model display names
# ──────────────────────────────────────────────
MODEL_DISPLAY_NAMES = {
    "DummyClassifier": "Dummy (Baseline)",
    "LogisticRegression": "Logistic Regression",
    "DecisionTreeClassifier": "Decision Tree",
    "RandomForestClassifier": "Random Forest",
    "GradientBoostingClassifier": "Gradient Boosting",
    "HistGradientBoostingClassifier": "Hist Gradient Boosting",
}

# ──────────────────────────────────────────────
# App metadata
# ──────────────────────────────────────────────
APP_TITLE = "SmartStay AI"
APP_VERSION = "1.0.0"
APP_DESCRIPTION = (
    "Hotel Booking Cancellation Risk Prediction and Analytics System"
)
