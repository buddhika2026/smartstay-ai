"""
SmartStay AI — Batch Prediction Page.

Upload a CSV, validate columns, run predictions, show summary
KPIs, and provide a downloadable results file.
"""

import streamlit as st
import pandas as pd
import plotly.express as px

from src.config import PIPELINE_PATH, RISK_HIGH_THRESHOLD, RISK_LOW_THRESHOLD
from src.data_loader import load_uploaded_csv
from src.prediction import load_pipeline, predict_batch
from src.validation import validate_batch_columns

st.set_page_config(
    page_title="SmartStay AI — Batch Prediction",
    page_icon="📁",
    layout="wide",
)

st.markdown("""
<style>
    .main .block-container { max-width: 1200px; padding-top: 2rem; }
    .upload-area {
        background: #F9FAFB;
        border: 2px dashed #D1D5DB;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .summary-card {
        background: white;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    .summary-card .val { font-size: 1.6rem; font-weight: 800; }
    .summary-card .lbl { font-size: 0.82rem; color: #6B7280; }
    .val-low { color: #059669; }
    .val-med { color: #D97706; }
    .val-high { color: #DC2626; }
</style>
""", unsafe_allow_html=True)

st.markdown("## 📁 Batch Prediction")
st.caption("Upload a CSV file to score multiple bookings at once.")

# ── Check model ──
if not PIPELINE_PATH.exists():
    st.error("⚠️ Trained model not found. Please run the training pipeline first.")
    st.stop()


@st.cache_resource
def get_pipeline():
    return load_pipeline()


pipeline = get_pipeline()

# ── Upload ──
st.markdown("""
<div class="upload-area">
    <p style="font-size: 1.1rem; font-weight: 600; margin-bottom: 0.5rem;">📤 Upload Booking Data</p>
    <p style="color: #6B7280; font-size: 0.9rem;">
        CSV file with required booking columns (max 50 MB)
    </p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload CSV",
    type=["csv"],
    label_visibility="collapsed",
)

if uploaded_file is not None:
    # File size check (50 MB)
    if uploaded_file.size > 50 * 1024 * 1024:
        st.error("File size exceeds 50 MB. Please upload a smaller file.")
        st.stop()

    # Parse
    try:
        df = load_uploaded_csv(uploaded_file)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    # Validate columns
    errors = validate_batch_columns(df)
    if errors:
        st.error("**Schema Validation Failed:**")
        for err in errors:
            st.markdown(f"- {err}")
        st.stop()

    st.success(f"✅ File loaded successfully — **{len(df):,}** rows × **{df.shape[1]}** columns")

    # ── Preview ──
    with st.expander("📋 Data Preview", expanded=True):
        st.dataframe(df.head(20), width="stretch", hide_index=True)

    # ── Run predictions ──
    st.markdown("---")
    if st.button("🔮 Run Batch Predictions", width="stretch", type="primary"):
        with st.spinner("Running predictions…"):
            results_df = predict_batch(df, pipeline)

        st.success("✅ Predictions complete!")

        # ── Summary KPIs ──
        st.markdown("### 📊 Prediction Summary")

        total = len(results_df)
        n_cancelled = (results_df["predicted_booking_status"] == "Canceled").sum()
        n_not_cancelled = (results_df["predicted_booking_status"] == "Not_Canceled").sum()
        n_low = (results_df["cancellation_risk"] == "Low").sum()
        n_medium = (results_df["cancellation_risk"] == "Medium").sum()
        n_high = (results_df["cancellation_risk"] == "High").sum()
        avg_prob = results_df["cancellation_probability"].mean()

        cols = st.columns(7)
        kpis = [
            (f"{total:,}", "Total Bookings", ""),
            (f"{n_cancelled:,}", "Predicted Cancelled", "val-high"),
            (f"{n_not_cancelled:,}", "Predicted Not Cancelled", "val-low"),
            (f"{n_low:,}", "Low Risk", "val-low"),
            (f"{n_medium:,}", "Medium Risk", "val-med"),
            (f"{n_high:,}", "High Risk", "val-high"),
            (f"{avg_prob:.1%}", "Avg Probability", ""),
        ]
        for col, (val, lbl, cls) in zip(cols, kpis):
            col.markdown(f"""
            <div class="summary-card">
                <div class="val {cls}">{val}</div>
                <div class="lbl">{lbl}</div>
            </div>
            """, unsafe_allow_html=True)

        # ── Charts ──
        ch1, ch2 = st.columns(2)

        with ch1:
            st.markdown("#### Risk Distribution")
            risk_counts = results_df["cancellation_risk"].value_counts().reindex(
                ["Low", "Medium", "High"], fill_value=0
            ).reset_index()
            risk_counts.columns = ["Risk Level", "Count"]
            fig = px.pie(
                risk_counts, names="Risk Level", values="Count",
                color="Risk Level",
                color_discrete_map={"Low": "#059669", "Medium": "#F59E0B", "High": "#DC2626"},
                hole=0.45,
            )
            fig.update_traces(textposition="inside", textinfo="percent+value")
            fig.update_layout(height=350, margin=dict(t=20, b=20))
            st.plotly_chart(fig, width="stretch")

        with ch2:
            st.markdown("#### Probability Distribution")
            fig = px.histogram(
                results_df, x="cancellation_probability",
                nbins=30,
                color_discrete_sequence=["#4F46E5"],
                labels={"cancellation_probability": "Cancellation Probability"},
            )
            fig.add_vline(x=RISK_LOW_THRESHOLD, line_dash="dash", line_color="#F59E0B",
                          annotation_text=f"Low/Med ({RISK_LOW_THRESHOLD})")
            fig.add_vline(x=RISK_HIGH_THRESHOLD, line_dash="dash", line_color="#DC2626",
                          annotation_text=f"Med/High ({RISK_HIGH_THRESHOLD})")
            fig.update_layout(height=350, margin=dict(t=20, b=20))
            st.plotly_chart(fig, width="stretch")

        # ── Results table ──
        st.markdown("### 📋 Full Results")
        display_cols = list(results_df.columns)
        st.dataframe(results_df, width="stretch", hide_index=True)

        # ── Download ──
        csv_data = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Results CSV",
            data=csv_data,
            file_name="smartstay_batch_predictions.csv",
            mime="text/csv",
            width="stretch",
        )
