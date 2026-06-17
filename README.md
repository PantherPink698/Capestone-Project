# Bank Fraud Detection

---

## Table of Contents
- [1. Project Overview](#1-project-overview)
- [2. Problem Statement](#2-problem-statement)
- [3. Dataset](#3-dataset)
- [4. Feature Engineering](#4-feature-engineering)
- [5. Methodology](#5-methodology)
- [6. Model Architecture](#6-model-architecture)
- [7. Training Pipeline](#7-training-pipeline)
- [8. Streamlit Application](#8-streamlit-application)
- [9. Results & Evaluation](#9-results--evaluation)
- [10. Business Impact](#10-business-impact)
- [11. Limitations & Future Work](#11-limitations--future-work)

---
## 1. Project Overview

This capstone project implements an **end-to-end Machine Learning solution** for detecting fraudulent credit card transactions. The system provides **real-time risk scoring** and automated decision-making (Block/Review/Approve) through a user-friendly Streamlit dashboard.

**Key Technologies**: Python, Scikit-learn, imbalanced-learn, Streamlit, Plotly.

---

## 2. Problem Statement

Credit card fraud is a major concern for financial institutions. The dataset is highly imbalanced (~0.17% fraud cases), making traditional accuracy metrics misleading. The goal is to maximize fraud detection while minimizing financial losses from False Negatives and operational costs from False Positives.

---

## 3. Dataset

- **File**: `data.csv`
- **Features**: V1–V28 (PCA components), Amount, Class (target)
- **Challenge**: Severe class imbalance + temporal nature of transactions

---

## 4. Feature Engineering

Feature engineering played a crucial role in improving model performance.

### Engineered Features:

```python
# 1. Log Transformation
df['log_amount'] = np.log1p(df['Amount'])

# 2. Amount Risk Band
def amount_risk_band(amount):
    if amount < 2:    return 0
    elif amount < 50: return 1
    elif amount < 200: return 2
    else:             return 3
df['amount_risk_band'] = df['Amount'].apply(amount_risk_band)

# 3. Standardized Deviation
amount_mean = train_df['Amount'].mean()
amount_std  = train_df['Amount'].std()
df['amount_deviation'] = (df['Amount'] - amount_mean) / amount_std

# 4. Rolling Fraud Rate (Temporal Feature)
df['rolling_fraud_rate'] = (
    df['Class'].shift(1)
    .rolling(window=5000, min_periods=1)
    .mean()
    .fillna(0)
)
Final Feature Set: 32 features (V1-V28 + 4 engineered features)
```
## 5. Methodology

Data Split: 80/20 time-based split (chronological order preserved)
Class Imbalance: SMOTE (Synthetic Minority Over-sampling Technique) applied only on training data
Scaling: StandardScaler
Model: Ensemble learning using Random Forest


## 6. Model Architecture
Model: RandomForestClassifier
Pipeline:
```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

model = Pipeline([
    ('scaler', StandardScaler()),
    ('rf', RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        class_weight='balanced_subsample',
        random_state=42,
        n_jobs=-1
    ))
])
```
### Why Random Forest?

Robust to overfitting
Handles high-dimensional data well
Good interpretability via feature importance
Works effectively with SMOTE


## 7. Training Pipeline

Load data → Clean column names
Feature Engineering
Train/Test Split
Apply SMOTE on X_train, y_train
Train Pipeline
Predict probabilities on test set
Dynamic Thresholding using percentiles


## 8. Streamlit Application
The web app includes 5 tabs:

Overview: KPIs + Visualizations
Model Performance: ROC-AUC, PR-AUC, Confusion Matrix
Cost Analysis: Custom cost simulation
Transactions: Risk table with filters
Predict: Live transaction scoring

Caching: @st.cache_resource for fast reloads

## 9. Results & Evaluation
Key Metrics:

ROC-AUC
PR-AUC (more relevant for imbalanced data)
Fraud Detection Rate
Net Cost Savings (custom business metric)


## 10. Business Impact

Significant reduction in fraud losses
Clear ROI through cost-benefit analysis
Actionable decisions for operations team


## 11. Limitations & Future Work
Limitations:

Black-box nature of Random Forest
Static thresholds
Dependency on historical rolling features

Future Enhancements:

SHAP/LIME for explainability
XGBoost / LightGBM comparison
Real-time deployment (Kafka + FastAPI)
Model monitoring & drift detection

## Author

[panther pink] · [GitHub](https://github.com/PantherPink698) · [LinkedIn](https://www.linkedin.com/in/tehreem-shafiq-14331218a/)


