"""
SmartStay AI — Cancellation Predictor.

Interactive form for predicting whether a single booking is likely to
be cancelled, with probability, risk level, and interpretation.
"""

import streamlit as st
import pandas as pd
import json

from src.config import (
    APP_TITLE,
    COLUMN_LABELS,
    METADATA_PATH,
    PIPELINE_PATH,
    RISK_HIGH_THRESHOLD,
    RISK_LOW_THRESHOLD,
    get_risk_level,
)
from src.prediction import load_pipeline, predict_single

st.set_page_config(
    page_title="SmartStay AI — Predictor",
    page_icon="🔮",
    layout="wide",
)

st.markdown("""
<style>
    .main .block-container { max-width: 1100px; padding-top: 2rem; }
    .result-card {
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin-bottom: 1rem;
    }
    .result-low { background: linear-gradient(135deg, #D1FAE5 0%, #A7F3D0 100%); border: 2px solid #059669; }
    .result-medium { background: linear-gradient(135deg, #FEF3C7 0%, #FDE68A 100%); border: 2px solid #F59E0B; }
    .result-high { background: linear-gradient(135deg, #FEE2E2 0%, #FECACA 100%); border: 2px solid #DC2626; }
    .result-card h2 { margin: 0 0 0.5rem 0; font-size: 1.8rem; }
    .result-card .prob { font-size: 2.5rem; font-weight: 800; }
    .prob-low { color: #059669; }
    .prob-medium { color: #D97706; }
    .prob-high { color: #DC2626; }
    .interpretation-box {
        background: #F9FAFB;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 1.2rem;
        margin-top: 1rem;
    }
    .warning-strip {
        background: #FEF3C7;
        border: 1px solid #F59E0B;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        font-size: 0.85rem;
        color: #92400E;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("## 🔮 Cancellation Predictor")
st.caption("Enter booking details to predict the cancellation risk for a single reservation.")

# ── Check model ──
if not PIPELINE_PATH.exists():
    st.error("⚠️ Trained model not found. Please run the training pipeline first.")
    st.stop()


@st.cache_resource
def get_pipeline():
    return load_pipeline()


pipeline = get_pipeline()

# ── Load dataset for categorical options ──
from src.config import DATASET_PATH

default_meal_plans = ["Meal Plan 1", "Meal Plan 2", "Meal Plan 3", "Not Selected"]
default_room_types = [f"Room_Type {i}" for i in range(1, 8)]
default_segments = ["Online", "Offline", "Corporate", "Aviation", "Complementary"]

if DATASET_PATH.exists():
    try:
        _df = pd.read_csv(DATASET_PATH)
        _df.columns = _df.columns.str.strip()
        for c in _df.select_dtypes(include=["object", "string"]).columns:
            _df[c] = _df[c].str.strip()
        default_meal_plans = sorted(_df["type_of_meal_plan"].unique().tolist())
        default_room_types = sorted(_df["room_type_reserved"].unique().tolist())
        default_segments = sorted(_df["market_segment_type"].unique().tolist())
    except Exception:
        pass

# ── Input Form ──
st.markdown("### 📝 Booking Details")

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Guest Information**")
        no_of_adults = st.number_input("Number of Adults", min_value=0, max_value=20, value=2, step=1)
        no_of_children = st.number_input("Number of Children", min_value=0, max_value=10, value=0, step=1)
        repeated_guest = st.selectbox("Repeated Guest", [0, 1], format_func=lambda x: "Yes" if x else "No")
        no_of_special_requests = st.number_input("Special Requests", min_value=0, max_value=5, value=0, step=1)

    with col2:
        st.markdown("**Stay Information**")
        no_of_weekend_nights = st.number_input("Weekend Nights", min_value=0, max_value=7, value=1, step=1)
        no_of_week_nights = st.number_input("Week Nights", min_value=0, max_value=17, value=2, step=1)
        type_of_meal_plan = st.selectbox("Meal Plan", default_meal_plans)
        room_type_reserved = st.selectbox("Room Type", default_room_types)

    with col3:
        st.markdown("**Booking Information**")
        lead_time = st.number_input("Lead Time (days)", min_value=0, max_value=500, value=100, step=1)
        avg_price_per_room = st.number_input("Average Price per Room (€)", min_value=0.0, max_value=5000.0, value=100.0, step=0.5)
        market_segment_type = st.selectbox("Market Segment", default_segments)
        required_car_parking_space = st.selectbox("Car Parking Space", [0, 1], format_func=lambda x: "Yes" if x else "No")

    col4, col5 = st.columns(2)
    with col4:
        st.markdown("**Arrival Date**")
        arrival_year = st.number_input("Arrival Year", min_value=2017, max_value=2030, value=2018, step=1)
        arrival_month = st.number_input("Arrival Month", min_value=1, max_value=12, value=6, step=1)
        arrival_date = st.number_input("Arrival Day", min_value=1, max_value=31, value=15, step=1)

    with col5:
        st.markdown("**Booking History**")
        no_of_previous_cancellations = st.number_input(
            "Previous Cancellations", min_value=0, max_value=20, value=0, step=1
        )
        no_of_previous_bookings_not_canceled = st.number_input(
            "Previous Non-Cancelled Bookings", min_value=0, max_value=60, value=0, step=1
        )

    submitted = st.form_submit_button("🔮 Predict Cancellation Risk", width="stretch")

# ── Validation & Prediction ──
if submitted:
    # Validate
    errors = []
    if no_of_adults + no_of_children == 0:
        errors.append("Total guests cannot be zero — at least one adult or child is required.")
    if no_of_adults < 0 or no_of_children < 0:
        errors.append("Guest counts cannot be negative.")
    if lead_time < 0:
        errors.append("Lead time cannot be negative.")
    if avg_price_per_room < 0:
        errors.append("Room price cannot be negative.")

    if errors:
        for err in errors:
            st.error(err)
    else:
        input_data = {
            "no_of_adults": no_of_adults,
            "no_of_children": no_of_children,
            "no_of_weekend_nights": no_of_weekend_nights,
            "no_of_week_nights": no_of_week_nights,
            "type_of_meal_plan": type_of_meal_plan,
            "required_car_parking_space": required_car_parking_space,
            "room_type_reserved": room_type_reserved,
            "lead_time": lead_time,
            "arrival_year": arrival_year,
            "arrival_month": arrival_month,
            "arrival_date": arrival_date,
            "market_segment_type": market_segment_type,
            "repeated_guest": repeated_guest,
            "no_of_previous_cancellations": no_of_previous_cancellations,
            "no_of_previous_bookings_not_canceled": no_of_previous_bookings_not_canceled,
            "avg_price_per_room": avg_price_per_room,
            "no_of_special_requests": no_of_special_requests,
        }

        try:
            result = predict_single(input_data, pipeline)
            prob = result["probability"]
            risk = result["risk_level"]
            label = result["predicted_label"]

            risk_class = risk.lower()
            icon = {"Low": "✅", "Medium": "⚠️", "High": "🚨"}.get(risk, "❓")

            st.markdown("---")
            st.markdown("### 📋 Prediction Result")

            # Result card
            st.markdown(f"""
            <div class="result-card result-{risk_class}">
                <h2>{icon} {risk} Cancellation Risk</h2>
                <div class="prob prob-{risk_class}">{prob:.1%}</div>
                <p style="font-size: 1rem; margin-top: 0.5rem;">
                    Predicted Status: <strong>{label.replace('_', ' ')}</strong>
                </p>
            </div>
            """, unsafe_allow_html=True)

            # Interpretation
            if risk == "Low":
                interp = (
                    "This booking shows a **low likelihood** of cancellation. "
                    "Standard procedures are likely sufficient."
                )
            elif risk == "Medium":
                interp = (
                    "This booking has a **moderate cancellation risk**. "
                    "Consider sending a booking confirmation reminder or offering "
                    "flexible rebooking options."
                )
            else:
                interp = (
                    "This booking is flagged as **high cancellation risk**. "
                    "Proactive engagement — such as a courtesy call, deposit "
                    "confirmation or waitlisting a replacement — may reduce "
                    "potential revenue loss."
                )

            st.markdown(f"""
            <div class="interpretation-box">
                <strong>💡 Operational Interpretation</strong><br>
                {interp}
            </div>
            """, unsafe_allow_html=True)

            # Key factors
            st.markdown("#### 🔑 Key Input Factors")
            factor_col1, factor_col2, factor_col3 = st.columns(3)
            factor_col1.metric("Lead Time", f"{lead_time} days")
            factor_col2.metric("Room Price", f"€{avg_price_per_room:.2f}")
            factor_col3.metric("Total Nights", f"{no_of_weekend_nights + no_of_week_nights}")

            factor_col4, factor_col5, factor_col6 = st.columns(3)
            factor_col4.metric("Special Requests", no_of_special_requests)
            factor_col5.metric("Previous Cancellations", no_of_previous_cancellations)
            factor_col6.metric("Repeated Guest", "Yes" if repeated_guest else "No")

            # Threshold info
            st.markdown(f"""
            <div class="interpretation-box">
                <strong>📊 Risk Thresholds</strong><br>
                • <strong>Low:</strong> probability &lt; {RISK_LOW_THRESHOLD:.0%}<br>
                • <strong>Medium:</strong> {RISK_LOW_THRESHOLD:.0%} ≤ probability &lt; {RISK_HIGH_THRESHOLD:.0%}<br>
                • <strong>High:</strong> probability ≥ {RISK_HIGH_THRESHOLD:.0%}
            </div>
            """, unsafe_allow_html=True)

            # Warning
            st.markdown("""
            <div class="warning-strip">
                ⚠️ <strong>Responsible Use:</strong> This prediction is a probabilistic estimate,
                not a guarantee. It should support — not replace — human decision-making.
                Do not use this output to automatically deny or penalise bookings.
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")
