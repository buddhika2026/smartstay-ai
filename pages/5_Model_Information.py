"""
SmartStay AI — Model Information Page.

Provides the model card content: overview, intended use, limitations,
risks, responsible use, and technical details.
"""

import json

import streamlit as st

from src.config import (
    APP_DESCRIPTION,
    APP_TITLE,
    APP_VERSION,
    METADATA_PATH,
    MODEL_DISPLAY_NAMES,
    RISK_HIGH_THRESHOLD,
    RISK_LOW_THRESHOLD,
)

st.set_page_config(
    page_title="SmartStay AI — Model Information",
    page_icon="📄",
    layout="wide",
)

st.markdown("""
<style>
    .main .block-container { max-width: 1000px; padding-top: 2rem; }
    .card {
        background: #F9FAFB;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 1.4rem;
        margin-bottom: 1rem;
    }
    .card h4 { margin-top: 0; color: #1F2937; }
    .warning-box {
        background: linear-gradient(135deg, #FEF3C7 0%, #FDE68A 100%);
        border: 1px solid #F59E0B;
        border-radius: 12px;
        padding: 1rem 1.3rem;
    }
    .warning-box p { color: #92400E; font-size: 0.9rem; margin: 0; }
</style>
""", unsafe_allow_html=True)

st.markdown("## 📄 Model Information")
st.caption("Comprehensive model card for documentation and responsible use.")

# ── Load metadata if available ──
metadata = {}
selected_model = "Not yet trained"
training_date = "N/A"
test_metrics = {}

if METADATA_PATH.exists():
    with open(METADATA_PATH) as f:
        metadata = json.load(f)
    selected_model = metadata.get("selected_model", "Unknown")
    training_date = metadata.get("training_date", "N/A")[:19]
    test_metrics = metadata.get("test_metrics", {})

display_name = MODEL_DISPLAY_NAMES.get(selected_model, selected_model)

# ── Model Overview ──
st.markdown(f"""
<div class="card">
    <h4>🏨 Model Overview</h4>
    <p><strong>{APP_TITLE}</strong> — {APP_DESCRIPTION}</p>
    <p>This system uses a supervised binary classification model to predict whether a hotel
    booking will be cancelled. It outputs a cancellation probability and assigns a risk
    level (Low, Medium, or High) to help hotel staff prioritise follow-up actions.</p>
    <table>
        <tr><td><strong>Version</strong></td><td>{APP_VERSION}</td></tr>
        <tr><td><strong>Selected Model</strong></td><td>{display_name}</td></tr>
        <tr><td><strong>Training Date</strong></td><td>{training_date}</td></tr>
        <tr><td><strong>Task</strong></td><td>Binary Classification</td></tr>
        <tr><td><strong>Framework</strong></td><td>scikit-learn + Streamlit</td></tr>
    </table>
</div>
""", unsafe_allow_html=True)

# ── Intended Users ──
st.markdown("""
<div class="card">
    <h4>👥 Intended Users</h4>
    <ul>
        <li>Hotel revenue managers and front-desk staff</li>
        <li>Operations analysts looking to understand cancellation patterns</li>
        <li>Academic researchers and students studying ML classification</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# ── Intended Uses ──
st.markdown("""
<div class="card">
    <h4>✅ Intended Uses</h4>
    <ul>
        <li>Identifying bookings with elevated cancellation risk for proactive follow-up</li>
        <li>Supporting overbooking and yield-management strategies</li>
        <li>Understanding which features correlate with cancellation behaviour</li>
        <li>Educational purposes demonstrating an end-to-end ML workflow</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# ── Inappropriate Uses ──
st.markdown("""
<div class="card">
    <h4>🚫 Inappropriate Uses</h4>
    <ul>
        <li>Automatically denying, cancelling or penalising bookings without human review</li>
        <li>Discriminating against guests based on personal characteristics</li>
        <li>Using as a legal or contractual basis for any booking decision</li>
        <li>Deploying in safety-critical systems without further validation</li>
        <li>Treating predictions as guaranteed outcomes</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# ── Input & Output ──
st.markdown(f"""
<div class="card">
    <h4>📥 Input & Output Summary</h4>
    <p><strong>Inputs:</strong> 16 booking features including guest count, stay duration,
    meal plan, room type, lead time, price, market segment, booking history, and arrival date.</p>
    <p><strong>Engineered Features:</strong> 11 additional features derived from raw inputs
    (e.g. total_nights, price_per_guest, previous_cancellation_ratio).</p>
    <p><strong>Outputs:</strong></p>
    <ul>
        <li>Predicted class: Canceled or Not_Canceled</li>
        <li>Cancellation probability (0–1)</li>
        <li>Risk level: Low (&lt;{RISK_LOW_THRESHOLD:.0%}), Medium ({RISK_LOW_THRESHOLD:.0%}–{RISK_HIGH_THRESHOLD:.0%}), High (≥{RISK_HIGH_THRESHOLD:.0%})</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# ── Dataset Summary ──
st.markdown("""
<div class="card">
    <h4>📊 Dataset Summary</h4>
    <ul>
        <li><strong>Source:</strong> Kaggle Hotel Reservations Dataset</li>
        <li><strong>Records:</strong> ~36,000 bookings</li>
        <li><strong>Features:</strong> 17 input features + 1 target (booking_status)</li>
        <li><strong>Split:</strong> 80% training / 20% test (stratified, random_state=42)</li>
        <li><strong>Target balance:</strong> Approximately 67% Not_Canceled, 33% Canceled</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# ── Evaluation Summary ──
if test_metrics:
    st.markdown(f"""
    <div class="card">
        <h4>📈 Evaluation Summary</h4>
        <table>
            <tr><th>Metric</th><th>Value</th></tr>
            <tr><td>Accuracy</td><td>{test_metrics.get('accuracy', 'N/A')}</td></tr>
            <tr><td>Precision</td><td>{test_metrics.get('precision', 'N/A')}</td></tr>
            <tr><td>Recall</td><td>{test_metrics.get('recall', 'N/A')}</td></tr>
            <tr><td>F1 Score</td><td>{test_metrics.get('f1', 'N/A')}</td></tr>
            <tr><td>ROC-AUC</td><td>{test_metrics.get('roc_auc', 'N/A')}</td></tr>
            <tr><td>PR-AUC</td><td>{test_metrics.get('pr_auc', 'N/A')}</td></tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

# ── Limitations ──
st.markdown("""
<div class="card">
    <h4>⚠️ Limitations</h4>
    <ul>
        <li>Trained on a single Kaggle dataset — may not generalise to other hotels,
        regions, or time periods.</li>
        <li>Does not account for external events (pandemics, weather, local events).</li>
        <li>Feature engineering relies on available columns; richer data (e.g. guest
        reviews, payment method) could improve performance.</li>
        <li>Thresholds for risk levels are configurable but were not optimised
        against a specific business cost function.</li>
        <li>The model cannot capture real-time changes in guest behaviour.</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# ── Risks ──
st.markdown("""
<div class="card">
    <h4>🔒 Risks</h4>
    <ul>
        <li><strong>Fairness:</strong> The model may reflect biases present in the
        training data (e.g. market-segment correlations).</li>
        <li><strong>Reliability:</strong> Performance may degrade on data distributions
        substantially different from training.</li>
        <li><strong>Over-reliance:</strong> Users may place too much trust in predictions
        and neglect human judgement.</li>
        <li><strong>Privacy:</strong> While the training data is anonymised, deployed
        systems should handle guest data responsibly.</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# ── Responsible Use ──
st.markdown(f"""
<div class="warning-box">
    <p><strong>⚠️ Responsible Use Statement</strong></p>
    <p>SmartStay AI is a <strong>decision-support tool</strong>. Its predictions are
    probabilistic estimates derived from historical data patterns. They should
    <strong>never</strong> be used as the sole basis for denying bookings, penalising
    guests, or making automated decisions that affect individuals.</p>
    <p>Always combine model outputs with domain expertise, human judgement, and
    applicable regulations. Monitor model performance over time and retrain when
    the underlying data distribution changes significantly.</p>
</div>
""", unsafe_allow_html=True)

# ── Threshold Definitions ──
st.markdown(f"""
<div class="card">
    <h4>📐 Risk Threshold Definitions</h4>
    <table>
        <tr><th>Risk Level</th><th>Probability Range</th><th>Suggested Action</th></tr>
        <tr><td>🟢 Low</td><td>&lt; {RISK_LOW_THRESHOLD:.0%}</td><td>Standard processing</td></tr>
        <tr><td>🟡 Medium</td><td>{RISK_LOW_THRESHOLD:.0%} – {RISK_HIGH_THRESHOLD:.0%}</td><td>Send confirmation reminder</td></tr>
        <tr><td>🔴 High</td><td>≥ {RISK_HIGH_THRESHOLD:.0%}</td><td>Proactive engagement / overbooking buffer</td></tr>
    </table>
    <p><em>Thresholds are configurable in <code>src/config.py</code> and should be calibrated
    to the hotel's specific cost structure.</em></p>
</div>
""", unsafe_allow_html=True)
