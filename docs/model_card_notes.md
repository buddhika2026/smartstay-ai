# SmartStay AI — Model Card Notes

This document provides structured notes to support the creation of a
professional Model Card following the format proposed by Mitchell et al.
(2019).

---

## Model Details

| Field | Value |
|-------|-------|
| **Name** | SmartStay AI Cancellation Predictor |
| **Version** | 1.0.0 |
| **Type** | Supervised Binary Classification |
| **Framework** | scikit-learn |
| **Interface** | Streamlit web application |
| **Training Date** | See `artifacts/model_metadata.json` |
| **Selected Algorithm** | See `artifacts/model_metadata.json` |

---

## Intended Use

### Primary Use Case
Decision support for hotel revenue managers and front-desk staff to
identify bookings with elevated cancellation risk, enabling proactive
measures (reminders, flexible rebooking, overbooking management).

### Out-of-Scope Uses
- Automatic denial of bookings
- Punitive actions against guests
- Deployment without human oversight
- Use in legal or contractual contexts
- Application to datasets from different domains

---

## Training Data

- **Source:** Kaggle Hotel Reservations Dataset
- **Size:** ~36,000 records
- **Split:** 80% train / 20% test (stratified, random_state=42)
- **Preprocessing:** Median imputation (numerical), most-frequent imputation
  (categorical), StandardScaler, OneHotEncoder(handle_unknown="ignore")

---

## Evaluation Data

The 20% hold-out test set, stratified to preserve class proportions.
5-fold stratified cross-validation on the training set for generalisation
estimates.

---

## Metrics

| Metric | Purpose |
|--------|---------|
| Accuracy | Overall correctness |
| Precision | Among predicted cancellations, how many truly cancel |
| Recall | Among actual cancellations, how many were caught |
| F1 Score | Harmonic mean of precision and recall |
| ROC-AUC | Discrimination ability across all thresholds |
| PR-AUC | Performance under class imbalance |

Actual values are recorded in `artifacts/model_metrics.csv` and
`artifacts/model_metadata.json`.

---

## Ethical Considerations

- **Fairness:** The model may amplify biases in historical booking data
  (e.g. correlations between market segment and cancellation).
- **Privacy:** Training data is anonymised. Deployed systems must comply
  with applicable data-protection regulations (e.g. GDPR).
- **Transparency:** Model outputs include probabilities and risk levels,
  not opaque yes/no decisions.

---

## Caveats and Recommendations

1. Retrain periodically as booking patterns evolve.
2. Monitor for data drift and performance degradation.
3. Calibrate risk thresholds to the hotel's specific cost function.
4. Never use as the sole decision-making mechanism.
5. Consider fairness audits before production deployment.

---

## References

- Mitchell, M., et al. (2019). Model Cards for Model Reporting. *FAT*.
- Kaggle Hotel Reservations Dataset.
