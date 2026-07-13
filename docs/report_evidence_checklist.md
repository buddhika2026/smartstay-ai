# SmartStay AI — Report Evidence Checklist

Use this checklist to capture all required screenshots and visuals for your report. Each item should be a genuine screenshot from your running system — **do not fabricate images**.

## 1. Dataset Inspection
- [ ] Screenshot of the raw dataset loaded in the notebook (`.head()` output)
- [ ] Screenshot of `df.shape`, `df.dtypes`, and `df.describe()` outputs
- [ ] Screenshot of the validation report output

## 2. Missing-Value Analysis
- [ ] Screenshot showing missing-value counts (or confirmation of zero missing values)
- [ ] Screenshot of any imputation strategy documentation

## 3. Exploratory Data Analysis (EDA)
- [ ] Booking status distribution chart (pie or bar)
- [ ] Bookings by arrival month
- [ ] Cancellation rate by market segment
- [ ] Cancellation rate by room type
- [ ] Cancellation rate by meal plan
- [ ] Lead-time distribution (histogram/box)
- [ ] Room-price distribution (histogram/box)
- [ ] Special requests vs cancellation
- [ ] Repeated guests vs cancellation
- [ ] Correlation heatmap

## 4. Preprocessing
- [ ] Screenshot of the preprocessing pipeline definition
- [ ] Screenshot showing numerical and categorical feature lists
- [ ] Screenshot of train/test split sizes

## 5. Feature Engineering
- [ ] Screenshot of the `engineer_features` function or its output
- [ ] List of 11 engineered features and their descriptions

## 6. Model Implementation
- [ ] Screenshot of model definitions (6 classifiers)
- [ ] Screenshot of pipeline construction (ColumnTransformer + classifier)

## 7. Genuine Debugging Evidence
- [ ] Screenshot of any real error encountered and fixed
- [ ] Screenshot of iterative improvement notes (e.g. hyperparameter changes)
- [ ] **Do not fabricate debugging screenshots**

## 8. Model Comparison
- [ ] Model comparison table (all 6 models with metrics)
- [ ] Bar chart comparing models

## 9. Cross-Validation
- [ ] Cross-validation results table
- [ ] CV mean and standard deviation for F1 and ROC-AUC

## 10. Confusion Matrix
- [ ] Confusion matrix heatmap for the selected model
- [ ] Explanation of TP, FP, TN, FN in the hotel context

## 11. ROC Curve
- [ ] ROC curve plot with AUC value
- [ ] Interpretation of the curve

## 12. Precision-Recall Curve
- [ ] PR curve plot with AUC value
- [ ] Discussion of precision-recall trade-off

## 13. Feature Importance
- [ ] Feature importance bar chart (top 20)
- [ ] Discussion of which features matter most

## 14. Streamlit Dashboard
- [ ] Home page screenshot
- [ ] Analytics Dashboard with KPI cards and charts
- [ ] All chart types visible in the dashboard

## 15. Manual Prediction
- [ ] Predictor form with sample input
- [ ] Prediction result showing risk level, probability, and interpretation
- [ ] Low-risk example
- [ ] High-risk example

## 16. Batch Prediction
- [ ] Upload interface
- [ ] Summary KPIs after batch prediction
- [ ] Risk distribution chart
- [ ] Downloadable results

## 17. GitHub Repository
- [ ] Screenshot of the repository structure on GitHub
- [ ] Screenshot of the notebook rendered on GitHub

## 18. Deployed Streamlit URL
- [ ] Screenshot of the live app on Streamlit Community Cloud
- [ ] Copy the URL for the report

---

> **Reminder:** All evidence must come from your actual running system. Fabricated screenshots are academic misconduct.
