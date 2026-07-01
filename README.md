# Data Analytics Internship Capstone Projects

This repository contains the graduation submission requirements completed for the conclusion of the Data Analytics Internship program at Codec Technologies.

## Included Implementations

### Project 1: Customer Churn Prediction
* **Objective**: Predict client churn vulnerabilities utilizing historical subscriber behavioral features.
* **Models Evaluated**: Random Forest Ensemble classification with balanced class weights.
* **Saved Outputs**: `churn_vs_tenure.png`, `roc_curve.png`

### Project 2: Sales Forecasting
* **Objective**: Model chronological sales trends and seasonal vectors to calculate forward inventory or cash expectations.
* **Approaches Used**: Time-series additive structural decomposition and dynamic moving average baselines.
* **Saved Outputs**: `sales_decomposition.png`, `sales_forecast_vs_actual.png`

---
## Local Setup & Run Commands
```bash
pip install numpy pandas matplotlib seaborn scikit-learn statsmodels
python churn_prediction.py
python sales_forecasting.py