# 🏨 SmartStay AI

**Hotel Booking Cancellation Risk Prediction and Analytics System**

SmartStay AI is a supervised machine-learning system that predicts the likelihood of hotel booking cancellations. It assigns each booking a cancellation probability and a risk level (Low, Medium or High) to help hotel staff make proactive operational decisions.

> ⚠️ **This is a decision-support tool**, not a guaranteed prediction system. Predictions should always be combined with human judgement.

---

## ✨ Features

- **Analytics Dashboard** — Interactive charts and KPIs from the hotel reservations dataset
- **Cancellation Predictor** — Real-time individual booking risk assessment
- **Batch Prediction** — Upload CSV files and score multiple bookings at once
- **Model Evaluation** — Comprehensive metrics, confusion matrix, ROC/PR curves, feature importance
- **Model Information** — Full model card with limitations, risks and responsible-use guidance
- **Jupyter Notebook** — Complete reproducible ML development workflow

---

## 🏗️ Architecture

```
smartstay-ai/
├── app.py                          # Streamlit home page
├── pages/
│   ├── 1_Analytics_Dashboard.py    # Interactive EDA
│   ├── 2_Cancellation_Predictor.py # Single prediction
│   ├── 3_Model_Evaluation.py       # Metrics & plots
│   ├── 4_Batch_Prediction.py       # CSV batch scoring
│   └── 5_Model_Information.py      # Model card
├── src/
│   ├── config.py                   # Central configuration
│   ├── data_loader.py              # CSV loading utilities
│   ├── validation.py               # Schema validation
│   ├── features.py                 # Feature engineering
│   ├── preprocessing.py            # sklearn pipelines
│   ├── training.py                 # Model training & tuning
│   ├── evaluation.py               # Metrics & plots
│   └── prediction.py               # Inference utilities
├── data/                           # Dataset folder
├── models/                         # Saved pipeline
├── artifacts/                      # Metrics, plots, metadata
├── notebooks/                      # Jupyter notebook
├── tests/                          # pytest test suite
├── docs/                           # Documentation
├── .streamlit/config.toml          # Streamlit theme
├── requirements.txt                # Dependencies
└── README.md                       # This file
```

---

## 📊 Dataset

This project uses the [Kaggle Hotel Reservations Dataset](https://www.kaggle.com/datasets/ahsan81/hotel-reservations-classification-dataset).

### Placement

Download the CSV and place it at:

```
data/Hotel_Reservations.csv
```

---

## 🚀 Local Setup

### Prerequisites

- Python 3.12+
- pip

### 1. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate    # macOS/Linux
# venv\Scripts\activate     # Windows
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Place Dataset

Download `Hotel_Reservations.csv` from Kaggle and place it in `data/`.

### 4. Train the Model

```bash
python3 -m src.training_script
```

Or run the Jupyter notebook:

```bash
jupyter notebook notebooks/SmartStay_AI_Development.ipynb
```

### 5. Run Streamlit

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_features.py -v

# Run with coverage (install pytest-cov first)
pytest tests/ -v --cov=src
```

---

## ☁️ Streamlit Community Cloud Deployment

1. Push the repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/).
3. Connect your GitHub repository.
4. Set **Main file path** to `app.py`.
5. Ensure `data/Hotel_Reservations.csv` is included in the repo (or use Git LFS for large files).
6. Ensure `models/smartstay_pipeline.joblib` is included.
7. Deploy.

### Requirements

The `requirements.txt` file is compatible with Streamlit Community Cloud. No additional configuration is needed.

---

## 📈 Models Trained

| Model | Description |
|-------|-------------|
| DummyClassifier | Baseline (most frequent) |
| LogisticRegression | Linear baseline |
| DecisionTreeClassifier | Interpretable tree |
| RandomForestClassifier | Ensemble of trees |
| GradientBoostingClassifier | Sequential boosting |
| HistGradientBoostingClassifier | Histogram-based boosting |

The best model is selected using a composite score weighting F1 (40%), ROC-AUC (30%), CV F1 (20%), and Recall (10%).

---

## ⚖️ Limitations

- Trained on a single Kaggle dataset — may not generalise to other hotels or regions.
- Does not account for external events (pandemics, weather, local events).
- Risk thresholds are configurable but not optimised against a specific cost function.
- The model cannot capture real-time changes in guest behaviour.

---

## 🛡️ Responsible Use

SmartStay AI is a **decision-support tool**. Predictions are probabilistic estimates, not guaranteed outcomes.

**Do NOT:**
- Use as the sole basis for denying bookings
- Penalise guests based on predictions
- Make automated decisions without human review
- Treat predictions as certain outcomes

**Always** combine model outputs with human judgement and domain expertise.

---

## 📝 Licence

This project is for educational purposes.

---

## 📧 Contact

For questions about this project, refer to the Model Information page in the Streamlit app.
