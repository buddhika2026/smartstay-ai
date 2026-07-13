# SmartStay AI — Project State

## Architecture
- **Type:** Supervised binary classification (Canceled vs Not_Canceled)
- **Framework:** scikit-learn pipeline + Streamlit multi-page app
- **Language:** Python 3.12

## Dataset Schema
- **File:** `data/Hotel_Reservations.csv`
- **Records:** ~36,000
- **Columns:** 19 (17 features + Booking_ID + booking_status)
- **Target:** `booking_status` → Canceled (1) / Not_Canceled (0)

## Completed Work
- [x] Project structure created
- [x] `src/config.py` — central configuration
- [x] `src/data_loader.py` — CSV loading (supports both filenames)
- [x] `src/validation.py` — schema validation, suspicious values
- [x] `src/features.py` — 11 deterministic engineered features
- [x] `src/preprocessing.py` — ColumnTransformer pipeline builder
- [x] `src/training.py` — 6 models, CV, tuning, artifact export
- [x] `src/evaluation.py` — metrics, confusion matrix, ROC/PR curves
- [x] `src/prediction.py` — single and batch prediction utilities
- [x] `src/training_script.py` — standalone training script
- [x] `app.py` — Streamlit home page
- [x] `pages/1_Analytics_Dashboard.py` — interactive EDA (10 charts)
- [x] `pages/2_Cancellation_Predictor.py` — validated prediction form
- [x] `pages/3_Model_Evaluation.py` — artifact-based evaluation display
- [x] `pages/4_Batch_Prediction.py` — CSV upload and batch scoring
- [x] `pages/5_Model_Information.py` — model card
- [x] `tests/` — 40/40 tests passing
- [x] `docs/` — Mermaid diagrams, evidence checklist, model card notes
- [x] `.streamlit/config.toml`, `requirements.txt`, `README.md`, `.gitignore`
- [x] `notebooks/SmartStay_AI_Development.ipynb` — 49 cells
- [x] **Training completed** — all 6 models trained, tuned, artifacts saved
- [x] **Streamlit running** at http://localhost:8501

## Pending Work
- [ ] Push to GitHub
- [ ] Deploy to Streamlit Community Cloud

## Selected Model
**RandomForestClassifier** (tuned with RandomizedSearchCV)
- Best params: n_estimators=300, max_depth=None, min_samples_split=2, min_samples_leaf=1

## Metrics (Test Set — Real Results)
| Metric | Value |
|--------|-------|
| Accuracy | 0.9013 |
| Precision | 0.8843 |
| Recall | 0.8040 |
| F1 Score | 0.8422 |
| ROC-AUC | 0.9545 |
| PR-AUC | 0.9309 |
| CV F1 (5-fold mean) | 0.8352 ± 0.0035 |
| CV ROC-AUC (5-fold mean) | 0.9490 ± 0.0019 |

## Important Decisions
1. Composite model selection: F1(40%) + ROC-AUC(30%) + CV F1(20%) + Recall(10%)
2. RF selected over HGBM: RF composite score 0.8705 vs HGBM 0.8636
3. Tuning improved RF F1: 0.8420 → 0.8422
4. Risk thresholds: Low < 0.35, Medium 0.35–0.65, High ≥ 0.65
5. data_loader now accepts both "Hotel_Reservations.csv" and "Hotel Reservations.csv"

## Known Issues
- None — all 40 tests pass, Streamlit running

## Next Step
Push to GitHub and deploy to Streamlit Community Cloud.
