"""
SmartStay AI — Secure Model Training Page.

Allows authorized users to retrain the machine learning pipeline
directly from the Streamlit application and download the artefacts.
"""

import io
import zipfile
from pathlib import Path

import streamlit as st

from src.config import ARTIFACT_DIR, PIPELINE_PATH
from src.training_script import run_training_pipeline




def create_zip_archive(directory: Path) -> io.BytesIO:
    """Creates an in-memory zip archive of a directory."""
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for file_path in directory.rglob("*"):
            if file_path.is_file() and not file_path.name.startswith("."):
                zip_file.write(file_path, file_path.relative_to(directory))
    zip_buffer.seek(0)
    return zip_buffer


st.set_page_config(
    page_title="Model Training | SmartStay AI",
    page_icon="⚙️",
    layout="wide",
)

st.title("⚙️ Model Training & Retraining")
st.write(
    "This secure portal allows authorised engineers to trigger a full model "
    "retraining pipeline using the latest dataset."
)



st.info(
    "**Note:** Training triggered here executes completely in the current session. "
    "The resulting models and artifacts are available for download below but will "
    "not be automatically pushed to the GitHub repository. To update the durable "
    "production model, download the pipeline here and push it from your local workspace."
)

if st.button("🚀 Start Training Pipeline", type="primary"):
    with st.spinner("Training models... This may take a few minutes (tuning hyperparameters)."):
        try:
            run_training_pipeline()
            st.success("✅ Training completed successfully!")
            st.session_state["training_completed"] = True
        except Exception as e:
            st.error(f"Training failed: {e}")
            st.exception(e)

if st.session_state.get("training_completed", False):
    st.success(
        "**🎉 Training Complete!**\n\n"
        "The latest model has been successfully trained and evaluated. "
        "You can now download the updated production pipeline (`.joblib`) and the evaluation "
        "artefacts (metrics, confusion matrix, ROC/PR curves) below."
    )
    st.subheader("📥 Download Artefacts")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if PIPELINE_PATH.exists():
            with open(PIPELINE_PATH, "rb") as f:
                pipeline_data = f.read()
            st.download_button(
                label="📦 Download Production Pipeline (.joblib)",
                data=pipeline_data,
                file_name="smartstay_pipeline.joblib",
                mime="application/octet-stream",
            )
            
    with col2:
        if ARTIFACT_DIR.exists():
            zip_buffer = create_zip_archive(ARTIFACT_DIR)
            st.download_button(
                label="📊 Download Evaluation Artefacts (.zip)",
                data=zip_buffer,
                file_name="smartstay_artifacts.zip",
                mime="application/zip",
            )
