"""
SmartStay AI — Analytics Dashboard.

Displays real dataset statistics and interactive Plotly charts.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

from src.config import DATASET_PATH, COLUMN_LABELS

st.set_page_config(
    page_title="SmartStay AI — Analytics",
    page_icon="📊",
    layout="wide",
)

st.markdown("""
<style>
    .main .block-container { max-width: 1200px; padding-top: 2rem; }
    .metric-card {
        background: white; border: 1px solid #E5E7EB; border-radius: 12px;
        padding: 1.2rem; text-align: center;
    }
    .metric-card .value { font-size: 1.8rem; font-weight: 800; color: #4F46E5; }
    .metric-card .label { font-size: 0.85rem; color: #6B7280; margin-top: 0.2rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("## 📊 Analytics Dashboard")
st.caption("Interactive exploration of the hotel reservations dataset.")

# ── Load dataset ──
if not DATASET_PATH.exists():
    st.error(f"Dataset not found at `{DATASET_PATH}`. Please place Hotel_Reservations.csv in the data/ folder.")
    st.stop()


@st.cache_data
def load_data():
    df = pd.read_csv(DATASET_PATH)
    df.columns = df.columns.str.strip()
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    for c in str_cols:
        df[c] = df[c].str.strip()
    return df


df = load_data()

# ── Sidebar Filters ──
with st.sidebar:
    st.markdown("### 🔍 Filters")

    # Market segment
    segments = ["All"] + sorted(df["market_segment_type"].unique().tolist())
    selected_segment = st.selectbox("Market Segment", segments)

    # Room type
    rooms = ["All"] + sorted(df["room_type_reserved"].unique().tolist())
    selected_room = st.selectbox("Room Type", rooms)

    # Year
    years = ["All"] + sorted(df["arrival_year"].unique().tolist())
    selected_year = st.selectbox("Arrival Year", years)

# Apply filters
filtered = df.copy()
if selected_segment != "All":
    filtered = filtered[filtered["market_segment_type"] == selected_segment]
if selected_room != "All":
    filtered = filtered[filtered["room_type_reserved"] == selected_room]
if selected_year != "All":
    filtered = filtered[filtered["arrival_year"] == int(selected_year)]

# ── KPI Cards ──
total = len(filtered)
cancelled = (filtered["booking_status"] == "Canceled").sum()
cancel_rate = cancelled / total * 100 if total > 0 else 0
avg_lead = filtered["lead_time"].mean() if total > 0 else 0
avg_price = filtered["avg_price_per_room"].mean() if total > 0 else 0
avg_stay = (filtered["no_of_weekend_nights"] + filtered["no_of_week_nights"]).mean() if total > 0 else 0

cols = st.columns(6)
kpis = [
    (f"{total:,}", "Total Reservations"),
    (f"{cancelled:,}", "Cancelled Bookings"),
    (f"{cancel_rate:.1f}%", "Cancellation Rate"),
    (f"{avg_lead:.0f}", "Avg Lead Time (days)"),
    (f"€{avg_price:.2f}", "Avg Room Price"),
    (f"{avg_stay:.1f}", "Avg Stay (nights)"),
]
for col, (val, label) in zip(cols, kpis):
    col.markdown(f"""
    <div class="metric-card">
        <div class="value">{val}</div>
        <div class="label">{label}</div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ── Helper ──
PLOT_COLOURS = px.colors.qualitative.Set2
CANCEL_COLOURS = {"Canceled": "#DC2626", "Not_Canceled": "#059669"}

# ── Row 1: Class Distribution & Bookings by Month ──
r1c1, r1c2 = st.columns(2)

with r1c1:
    st.markdown("#### 🎯 Booking Status Distribution")
    status_counts = filtered["booking_status"].value_counts().reset_index()
    status_counts.columns = ["Status", "Count"]
    fig = px.pie(
        status_counts, names="Status", values="Count",
        color="Status",
        color_discrete_map=CANCEL_COLOURS,
        hole=0.45,
    )
    fig.update_traces(textposition="inside", textinfo="percent+value")
    fig.update_layout(height=380, margin=dict(t=20, b=20))
    st.plotly_chart(fig, width="stretch")

with r1c2:
    st.markdown("#### 📅 Bookings by Arrival Month")
    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    monthly = filtered.groupby(["arrival_month", "booking_status"]).size().reset_index(name="Count")
    monthly["Month"] = monthly["arrival_month"].map(month_names)
    fig = px.bar(
        monthly, x="Month", y="Count", color="booking_status",
        barmode="group",
        color_discrete_map=CANCEL_COLOURS,
        category_orders={"Month": list(month_names.values())},
    )
    fig.update_layout(height=380, margin=dict(t=20, b=20), legend_title_text="Status")
    st.plotly_chart(fig, width="stretch")

# ── Row 2: Cancellation by Market Segment & Room Type ──
r2c1, r2c2 = st.columns(2)

with r2c1:
    st.markdown("#### 🏷️ Cancellation by Market Segment")
    seg = filtered.groupby(["market_segment_type", "booking_status"]).size().reset_index(name="Count")
    fig = px.bar(
        seg, x="market_segment_type", y="Count", color="booking_status",
        barmode="group",
        color_discrete_map=CANCEL_COLOURS,
        labels={"market_segment_type": "Market Segment"},
    )
    fig.update_layout(height=380, margin=dict(t=20, b=20), legend_title_text="Status")
    st.plotly_chart(fig, width="stretch")

with r2c2:
    st.markdown("#### 🛏️ Cancellation by Room Type")
    room = filtered.groupby(["room_type_reserved", "booking_status"]).size().reset_index(name="Count")
    fig = px.bar(
        room, x="room_type_reserved", y="Count", color="booking_status",
        barmode="group",
        color_discrete_map=CANCEL_COLOURS,
        labels={"room_type_reserved": "Room Type"},
    )
    fig.update_layout(height=380, margin=dict(t=20, b=20), legend_title_text="Status")
    st.plotly_chart(fig, width="stretch")

# ── Row 3: Meal Plan & Lead-Time Distribution ──
r3c1, r3c2 = st.columns(2)

with r3c1:
    st.markdown("#### 🍽️ Cancellation by Meal Plan")
    meal = filtered.groupby(["type_of_meal_plan", "booking_status"]).size().reset_index(name="Count")
    fig = px.bar(
        meal, x="type_of_meal_plan", y="Count", color="booking_status",
        barmode="group",
        color_discrete_map=CANCEL_COLOURS,
        labels={"type_of_meal_plan": "Meal Plan"},
    )
    fig.update_layout(height=380, margin=dict(t=20, b=20), legend_title_text="Status")
    st.plotly_chart(fig, width="stretch")

with r3c2:
    st.markdown("#### ⏱️ Lead-Time Distribution")
    fig = px.histogram(
        filtered, x="lead_time", color="booking_status",
        nbins=50,
        color_discrete_map=CANCEL_COLOURS,
        labels={"lead_time": "Lead Time (days)"},
        marginal="box",
    )
    fig.update_layout(height=380, margin=dict(t=20, b=20), legend_title_text="Status")
    st.plotly_chart(fig, width="stretch")

# ── Row 4: Price Distribution & Special Requests ──
r4c1, r4c2 = st.columns(2)

with r4c1:
    st.markdown("#### 💰 Room Price Distribution")
    fig = px.histogram(
        filtered, x="avg_price_per_room", color="booking_status",
        nbins=50,
        color_discrete_map=CANCEL_COLOURS,
        labels={"avg_price_per_room": "Average Price per Room (€)"},
        marginal="box",
    )
    fig.update_layout(height=380, margin=dict(t=20, b=20), legend_title_text="Status")
    st.plotly_chart(fig, width="stretch")

with r4c2:
    st.markdown("#### ✨ Special Requests vs Cancellation")
    sr = filtered.groupby(["no_of_special_requests", "booking_status"]).size().reset_index(name="Count")
    fig = px.bar(
        sr, x="no_of_special_requests", y="Count", color="booking_status",
        barmode="group",
        color_discrete_map=CANCEL_COLOURS,
        labels={"no_of_special_requests": "Number of Special Requests"},
    )
    fig.update_layout(height=380, margin=dict(t=20, b=20), legend_title_text="Status")
    st.plotly_chart(fig, width="stretch")

# ── Row 5: Repeated Guests & Correlation Heatmap ──
r5c1, r5c2 = st.columns(2)

with r5c1:
    st.markdown("#### 🔄 Repeated Guests vs Cancellation")
    rg = filtered.groupby(["repeated_guest", "booking_status"]).size().reset_index(name="Count")
    rg["Repeated Guest"] = rg["repeated_guest"].map({0: "No", 1: "Yes"})
    fig = px.bar(
        rg, x="Repeated Guest", y="Count", color="booking_status",
        barmode="group",
        color_discrete_map=CANCEL_COLOURS,
    )
    fig.update_layout(height=380, margin=dict(t=20, b=20), legend_title_text="Status")
    st.plotly_chart(fig, width="stretch")

with r5c2:
    st.markdown("#### 🔗 Correlation Heatmap (Numerical)")
    num_cols = filtered.select_dtypes(include=np.number).columns.tolist()
    # Remove ID-like columns if present
    num_cols = [c for c in num_cols if c not in ("Booking_ID",)]

    # Add encoded target for correlation
    corr_df = filtered[num_cols].copy()
    if "booking_status" in filtered.columns:
        corr_df["cancelled"] = (filtered["booking_status"] == "Canceled").astype(int)

    corr = corr_df.corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        aspect="auto",
    )
    fig.update_layout(height=500, margin=dict(t=20, b=20))
    st.plotly_chart(fig, width="stretch")

# ── Footer ──
st.divider()
st.caption(f"Showing {len(filtered):,} of {len(df):,} reservations after filters.")
