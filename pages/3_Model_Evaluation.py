"""
SmartStay AI — Model Evaluation Page.

Loads saved artifacts and displays model comparison, evaluation
metrics, confusion matrix, ROC/PR curves and feature importance.
"""

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    ARTIFACT_DIR,
    CLASS_DIST_PATH,
    CONFUSION_MATRIX_PATH,
    CV_RESULTS_PATH,
    FEATURE_IMPORTANCE_PATH,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_DISPLAY_NAMES,
    PR_CURVE_PATH,
    ROC_CURVE_PATH,
)

st.set_page_config(
    page_title="SmartStay AI — Evaluation",
    page_icon="📈",
    layout="wide",
)

st.markdown("""
<style>
    .main .block-container { max-width: 1200px; padding-top: 2rem; }
    .highlight-box {
        background: linear-gradient(135deg, #EEF2FF 0%, #E0E7FF 100%);
        border: 1px solid #C7D2FE;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
    }
    .rationale-box {
        background: #F0FDF4;
        border: 1px solid #86EFAC;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("## 📈 Model Evaluation")
st.caption("Review training results, model comparison and evaluation artefacts.")

# ── Check artifacts ──
if not METADATA_PATH.exists():
    st.warning("⚠️ No training artefacts found. Please run the training pipeline first.")
    st.stop()

# ── Load metadata ──
with open(METADATA_PATH) as f:
    metadata = json.load(f)

selected_model = metadata.get("selected_model", "Unknown")
display_name = MODEL_DISPLAY_NAMES.get(selected_model, selected_model)

st.markdown(f"""
<div class="highlight-box">
    <strong>🏆 Selected Model:</strong> {display_name}<br>
    <strong>📅 Training Date:</strong> {metadata.get('training_date', 'N/A')[:19]}<br>
    <strong>🔄 CV Folds:</strong> {metadata.get('cv_folds', 'N/A')}<br>
    <strong>🎲 Random State:</strong> {metadata.get('random_state', 'N/A')}
</div>
""", unsafe_allow_html=True)

# ── Test metrics of selected model ──
test_metrics = metadata.get("test_metrics", {})
if test_metrics:
    st.markdown("### 🎯 Selected Model — Test Metrics")
    m_cols = st.columns(6)
    metric_items = [
        ("Accuracy", test_metrics.get("accuracy", 0)),
        ("Precision", test_metrics.get("precision", 0)),
        ("Recall", test_metrics.get("recall", 0)),
        ("F1 Score", test_metrics.get("f1", 0)),
        ("ROC-AUC", test_metrics.get("roc_auc", 0)),
        ("PR-AUC", test_metrics.get("pr_auc", 0)),
    ]
    for col, (label, val) in zip(m_cols, metric_items):
        col.metric(label, f"{val:.4f}")

st.divider()

# ── Model Comparison Table ──
if METRICS_PATH.exists():
    st.markdown("### 📊 Model Comparison")
    metrics_df = pd.read_csv(METRICS_PATH)

    display_cols = ["model", "accuracy", "precision", "recall", "f1", "roc_auc",
                    "pr_auc", "train_time_s", "predict_time_s"]
    available_cols = [c for c in display_cols if c in metrics_df.columns]

    styled = metrics_df[available_cols].copy()
    styled.columns = [c.replace("_", " ").title() for c in available_cols]

    st.dataframe(
        styled.style.format({
            col: "{:.4f}" for col in styled.columns if col not in ("Model",)
        }).highlight_max(
            subset=[c for c in styled.columns if c not in ("Model", "Train Time S", "Predict Time S")],
            color="#C7D2FE",
        ),
        width="stretch",
        hide_index=True,
    )

    # Bar chart comparison
    bar_metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    bar_available = [m for m in bar_metrics if m in metrics_df.columns]
    if bar_available:
        melted = metrics_df.melt(
            id_vars="model", value_vars=bar_available,
            var_name="Metric", value_name="Score",
        )
        fig = px.bar(
            melted, x="model", y="Score", color="Metric",
            barmode="group",
            labels={"model": "Model"},
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_layout(height=400, margin=dict(t=20, b=20))
        st.plotly_chart(fig, width="stretch")

st.divider()

# ── Cross-Validation Results ──
if CV_RESULTS_PATH.exists():
    st.markdown("### 🔄 Cross-Validation Results")
    cv_df = pd.read_csv(CV_RESULTS_PATH)
    st.dataframe(cv_df, width="stretch", hide_index=True)

st.divider()

# ── Evaluation Plots ──
st.markdown("### 📉 Evaluation Plots")

plot_col1, plot_col2 = st.columns(2)

with plot_col1:
    if CONFUSION_MATRIX_PATH.exists():
        st.markdown("#### Confusion Matrix")
        st.image(str(CONFUSION_MATRIX_PATH), width="stretch")
    else:
        st.info("Confusion matrix not available.")

with plot_col2:
    if ROC_CURVE_PATH.exists():
        st.markdown("#### ROC Curve")
        st.image(str(ROC_CURVE_PATH), width="stretch")
    else:
        st.info("ROC curve not available.")

plot_col3, plot_col4 = st.columns(2)

with plot_col3:
    if PR_CURVE_PATH.exists():
        st.markdown("#### Precision-Recall Curve")
        st.image(str(PR_CURVE_PATH), width="stretch")
    else:
        st.info("Precision-recall curve not available.")

with plot_col4:
    if CLASS_DIST_PATH.exists():
        st.markdown("#### Class Distribution")
        st.image(str(CLASS_DIST_PATH), width="stretch")
    else:
        st.info("Class distribution not available.")

st.divider()

# ── Feature Importance ──
if FEATURE_IMPORTANCE_PATH.exists():
    st.markdown("### 🔑 Feature Importance")
    fi_df = pd.read_csv(FEATURE_IMPORTANCE_PATH)
    top_n = min(20, len(fi_df))
    fi_top = fi_df.head(top_n)

    fig = px.bar(
        fi_top, x="importance", y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="Viridis",
        labels={"importance": "Importance", "feature": "Feature"},
    )
    fig.update_layout(
        height=max(400, top_n * 25),
        yaxis=dict(autorange="reversed"),
        margin=dict(t=20, b=20),
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")

st.divider()

# ── Model Selection Rationale ──
st.markdown("### 🧠 Model Selection Rationale")

st.markdown(f"""
<div class="rationale-box">
    <p>The <strong>{display_name}</strong> was selected as the production model
    based on a composite score weighting:</p>
    <ul>
        <li><strong>F1 Score (40%):</strong> Balances precision and recall — critical for avoiding
        both unnecessary guest disruption (false positives) and missed cancellations (false negatives).</li>
        <li><strong>ROC-AUC (30%):</strong> Measures the model's ability to discriminate between
        cancelling and non-cancelling guests across all probability thresholds.</li>
        <li><strong>Cross-validation F1 (20%):</strong> Ensures the model generalises well and is
        not overfit to the training split.</li>
        <li><strong>Recall (10%):</strong> Catching genuine cancellations matters operationally —
        a missed cancellation (false negative) can cause overbooking problems.</li>
    </ul>
    <p><strong>Why not accuracy alone?</strong> If 67% of bookings are not cancelled, a model that always
    predicts "not cancelled" achieves 67% accuracy but catches zero cancellations. F1 and ROC-AUC
    give a more balanced and operationally meaningful evaluation.</p>
</div>
""", unsafe_allow_html=True)

# ── Error Interpretation ──
st.markdown("### ⚖️ Understanding Prediction Errors")

err_col1, err_col2 = st.columns(2)

with err_col1:
    st.markdown("""
    **🔴 False Negative** *(Missed Cancellation)*
    
    The booking actually cancels but the model predicted it as low risk.
    
    **Impact:** The hotel is caught off guard, potentially losing revenue
    from an empty room that could have been re-sold or waitlisted.
    """)

with err_col2:
    st.markdown("""
    **🟡 False Positive** *(False Alarm)*
    
    The booking was not cancelled but the model flagged it as high risk.
    
    **Impact:** Staff may waste effort on unnecessary follow-ups or,
    worse, may discourage a perfectly valid guest. This can harm
    customer experience.
    """)

# ── Best params ──
best_params = metadata.get("best_params")
if best_params:
    st.markdown("### ⚙️ Best Hyperparameters")
    st.json(best_params)
