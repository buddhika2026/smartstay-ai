"""
SmartStay AI — Home Page.

Provides project overview, business explanation, navigation cards
and responsible-use notice.
"""

import streamlit as st
from src.config import APP_DESCRIPTION, APP_TITLE, APP_VERSION, DATASET_PATH, PIPELINE_PATH

# ── Page config ──
st.set_page_config(
    page_title=f"{APP_TITLE} — Home",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──
st.markdown("""
<style>
    /* Global */
    .main .block-container {
        max-width: 1200px;
        padding-top: 2rem;
    }

    /* Hero */
    .hero-section {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 50%, #9333EA 100%);
        border-radius: 16px;
        padding: 3rem 2.5rem;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    .hero-section h1 {
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
        letter-spacing: -0.5px;
    }
    .hero-section p {
        font-size: 1.15rem;
        opacity: 0.92;
        max-width: 700px;
        margin: 0 auto;
        line-height: 1.6;
    }

    /* Status badges */
    .status-row {
        display: flex;
        gap: 1rem;
        justify-content: center;
        margin-top: 1.5rem;
        flex-wrap: wrap;
    }
    .status-badge {
        padding: 0.4rem 1.2rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-ok {
        background: rgba(5, 150, 105, 0.25);
        color: #6EE7B7;
        border: 1px solid rgba(110, 231, 183, 0.3);
    }
    .badge-warn {
        background: rgba(245, 158, 11, 0.25);
        color: #FCD34D;
        border: 1px solid rgba(252, 211, 77, 0.3);
    }

    /* Nav cards */
    .nav-card {
        background: white;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 1.6rem;
        text-align: center;
        transition: all 0.2s ease;
        height: 100%;
    }
    .nav-card:hover {
        border-color: #4F46E5;
        box-shadow: 0 4px 20px rgba(79, 70, 229, 0.12);
        transform: translateY(-2px);
    }
    .nav-icon {
        font-size: 2.2rem;
        margin-bottom: 0.6rem;
    }
    .nav-card h3 {
        font-size: 1.05rem;
        font-weight: 700;
        color: #1F2937;
        margin-bottom: 0.4rem;
    }
    .nav-card p {
        font-size: 0.88rem;
        color: #6B7280;
        line-height: 1.45;
    }

    /* Info sections */
    .info-box {
        background: #F9FAFB;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    .info-box h3 {
        color: #1F2937;
        font-size: 1.05rem;
        margin-bottom: 0.5rem;
    }

    /* Warning box */
    .warning-box {
        background: linear-gradient(135deg, #FEF3C7 0%, #FDE68A 100%);
        border: 1px solid #F59E0B;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-top: 1.5rem;
    }
    .warning-box p {
        color: #92400E;
        font-size: 0.9rem;
        margin: 0;
        line-height: 1.5;
    }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ──
with st.sidebar:
    st.markdown("### 🏨 SmartStay AI")
    st.caption(f"v{APP_VERSION}")
    st.divider()

    dataset_ok = DATASET_PATH.exists()
    model_ok = PIPELINE_PATH.exists()

    st.markdown("**System Status**")
    st.markdown(f"{'✅' if dataset_ok else '❌'} Dataset {'loaded' if dataset_ok else 'missing'}")
    st.markdown(f"{'✅' if model_ok else '❌'} Model {'ready' if model_ok else 'not trained'}")
    st.divider()
    st.caption("© 2026 SmartStay AI")


# ── Hero Section ──
dataset_ok = DATASET_PATH.exists()
model_ok = PIPELINE_PATH.exists()

st.markdown(f"""
<div class="hero-section">
    <h1>🏨 {APP_TITLE}</h1>
    <p>{APP_DESCRIPTION}</p>
    <div class="status-row">
        <span class="status-badge {'badge-ok' if dataset_ok else 'badge-warn'}">
            {'✓ Dataset Loaded' if dataset_ok else '⚠ Dataset Missing'}
        </span>
        <span class="status-badge {'badge-ok' if model_ok else 'badge-warn'}">
            {'✓ Model Ready' if model_ok else '⚠ Model Not Trained'}
        </span>
        <span class="status-badge badge-ok">v{APP_VERSION}</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ── About ──
col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="info-box">
        <h3>📋 What is SmartStay AI?</h3>
        <p>SmartStay AI is a <strong>decision-support tool</strong> that predicts
        the likelihood of hotel booking cancellations. It uses supervised
        machine-learning to analyse reservation features and assign a
        <strong>cancellation risk level</strong> (Low, Medium or High).</p>
        <p>The system is designed to help hotel staff identify potentially
        risky bookings so they can take proactive measures — such as
        offering flexible rebooking, sending reminders or adjusting
        overbooking strategies.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-box">
        <h3>⚙️ How Does It Work?</h3>
        <p><strong>1.</strong> Load the Kaggle Hotel Reservations dataset.<br>
        <strong>2.</strong> Clean, validate and engineer features.<br>
        <strong>3.</strong> Train multiple classifiers (Logistic Regression,
        Random Forest, Gradient Boosting, etc.).<br>
        <strong>4.</strong> Evaluate with cross-validation, F1, ROC-AUC, etc.<br>
        <strong>5.</strong> Select the best model and export a production pipeline.<br>
        <strong>6.</strong> Provide interactive dashboards, individual prediction,
        and batch scoring through this Streamlit app.</p>
    </div>
    """, unsafe_allow_html=True)


# ── Navigation Cards ──
st.markdown("### 🗂️ Navigate")
cards = st.columns(5)

nav_items = [
    ("📊", "Analytics Dashboard", "Explore dataset statistics, distributions and interactive charts."),
    ("🔮", "Cancellation Predictor", "Enter booking details and get a real-time risk prediction."),
    ("📈", "Model Evaluation", "Review model metrics, confusion matrix, ROC and PR curves."),
    ("📁", "Batch Prediction", "Upload a CSV file and score multiple bookings at once."),
    ("📄", "Model Information", "Read the model card, limitations and responsible-use notes."),
]

for col, (icon, title, desc) in zip(cards, nav_items):
    with col:
        st.markdown(f"""
        <div class="nav-card">
            <div class="nav-icon">{icon}</div>
            <h3>{title}</h3>
            <p>{desc}</p>
        </div>
        """, unsafe_allow_html=True)


# ── Dataset & Model Summary ──
st.markdown("### 📊 Quick Summary")

if dataset_ok:
    import pandas as pd
    try:
        df = pd.read_csv(DATASET_PATH)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Reservations", f"{len(df):,}")
        cancelled = (df["booking_status"].str.strip() == "Canceled").sum() if "booking_status" in df.columns else 0
        c2.metric("Cancelled Bookings", f"{cancelled:,}")
        rate = cancelled / len(df) * 100 if len(df) > 0 else 0
        c3.metric("Cancellation Rate", f"{rate:.1f}%")
        c4.metric("Features", f"{df.shape[1] - 2}")  # minus ID and target
    except Exception:
        st.info("Place the dataset at `data/Hotel_Reservations.csv` to see summary statistics.")
else:
    st.info("📂 Place the dataset at `data/Hotel_Reservations.csv` to see summary statistics.")

if model_ok:
    import json
    from src.config import METADATA_PATH
    if METADATA_PATH.exists():
        with open(METADATA_PATH) as f:
            meta = json.load(f)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Selected Model", meta.get("selected_model", "N/A"))
        test = meta.get("test_metrics", {})
        c2.metric("Test F1", f"{test.get('f1', 0):.4f}")
        c3.metric("Test ROC-AUC", f"{test.get('roc_auc', 0):.4f}")
        c4.metric("Training Date", meta.get("training_date", "N/A")[:10])


# ── Responsible Use ──
st.markdown("""
<div class="warning-box">
    <p><strong>⚠️ Responsible Use Notice:</strong> SmartStay AI is a
    <strong>decision-support tool</strong>. Predictions are probabilistic
    estimates, not guaranteed outcomes. Do not use this system as the sole
    basis for denying bookings, penalising guests or making automated
    decisions that affect individuals. Always combine model outputs with
    human judgement and domain expertise.</p>
</div>
""", unsafe_allow_html=True)
