# World Bank Poverty Prediction Challenge — Final Production Pipeline

## Overview

This repository contains a fully reproducible, production-grade machine learning pipeline developed for the World Bank Poverty Prediction Challenge hosted on DrivenData.

The objective of the competition is to estimate survey-level poverty distributions by predicting household consumption and aggregating predictions into calibrated poverty curves across predefined poverty thresholds.

This repository represents a complete end-to-end solution including preprocessing, model inference, poverty aggregation, and calibrated curve transformation.

The system is designed to be deterministic, modular, and suitable for professional machine learning workflows.

---

## Problem Definition

Participants are required to:

1. Predict per-household consumption values
2. Convert household predictions into poverty rates
3. Generate survey-level poverty distributions
4. Output a submission file containing poverty rates across thresholds

The evaluation metric is a weighted combination:

- Poverty Weighted Mean Absolute Percentage Error (wMAPE) — 90%
- Consumption Mean Absolute Percentage Error (MAPE) — 10%

Final score:
Weighted Score = 0.9 × Poverty wMAPE + 0.1 × Consumption MAPE


The final submission must contain one row per survey with monotonic poverty rates.

---

## Solution Architecture

The solution consists of four core stages:

1. Data preprocessing and encoding
2. Household consumption prediction using XGBoost
3. Weighted poverty rate aggregation per survey
4. Logit-space curve calibration and smoothing

---

## Model Summary

### Consumption Prediction Model
- Model: XGBoost Regressor
- Target: log(1 + per-capita consumption)
- Training strategy: Leave-One-Survey-Out cross-validation
- Input: encoded household-level features

Model artifact:
models/xgboost_model.joblib


---

### Feature Engineering and Encoding

Features are split into:

Numeric features:
- Household composition
- Demographic structure
- Regional indicators
- Consumption statistics

Categorical features:
- Asset ownership
- Utilities and infrastructure
- Employment and education indicators
- Binned consumption signals

Preprocessing steps:
- Median imputation for numeric features
- Constant imputation for categorical features
- Ordinal encoding for categorical variables
- ColumnTransformer used to ensure deterministic transformations

Encoder artifact:
models/encoder.joblib

Schema artifact:
models/features.pkl


---

## Poverty Rate Computation

After predicting consumption:

1. Convert log predictions back to original scale
2. Classify households below each poverty threshold
3. Apply survey weights
4. Aggregate into survey-level poverty rates

Weighted poverty rate formula:
poverty_rate = sum(weight_i * poor_i) / sum(weight_i)


This is repeated across all competition thresholds.

---

## Logit-Space Curve Calibration

Raw poverty curves often contain structural bias or irregularities.

To correct this, a logit-space transformation is applied:

1. Convert poverty rates to logit space
2. Apply calibrated linear transformation
3. Convert back using sigmoid
4. Enforce monotonicity
5. Clip values to [0, 1]

Final calibrated parameters:
alpha = 0.8917
beta = 0.0002
gamma = 0.0004


This step significantly improved validation performance and leaderboard score.

---

## Final Performance

Out-of-fold validation results:

| Metric | Score |
|--------|------|
| Poverty wMAPE | 0.0266 |
| Consumption MAPE | ~0.29 |
| Weighted Score | ~5.35 |

Performance evolution:

| Pipeline Stage | Weighted Score |
|---------------|---------------|
| Baseline XGBoost | ~10.14 |
| Smoothed + calibrated | ~8.19 |
| Final logit transform | ~5.35 |

The logit transformation produced the largest performance improvement.

---

## Repository Structure

Poverty_prediction_competition/
│
├── data/
│ ├── train.csv
│ ├── test.csv
│ └── processed/
│ ├── train_processed.csv
│ └── test_processed.csv
│
├── models/
│ ├── xgboost_model.joblib
│ ├── encoder.joblib
│ ├── features.pkl
│ └── logit_params.csv
│
├── outputs/
│ ├── predicted_household_consumption.csv
│ └── predicted_poverty_distribution.csv
│
├── src/
│ ├── preprocessing.py
│ ├── inference.py
│ ├── core/
│ ├── features/
│ ├── io/
│ ├── models/
│ └── poverty/
│
├── requirements.txt
└── README.md


---

## Installation

Create environment and install dependencies:

pip install -r requirements.txt


---

## Running the Pipeline

Always run commands from the project root directory.

### Step 1 — Preprocessing

python -m src.preprocessing

This step:
- Reads raw train/test data
- Applies fitted encoder
- Saves processed datasets

### Step 2 — Inference

python -m src.inference

This step:
- Loads trained XGBoost model
- Generates household consumption predictions
- Computes weighted poverty rates
- Applies calibrated logit transformation
- Produces final submission files

---

## Output Files

After inference completes:

outputs/predicted_household_consumption.csv
outputs/predicted_poverty_distribution.csv

## Submission Validation Requirements

Before submission ensure:

1. One row per survey_id
2. All poverty rates between 0 and 1
3. Rates monotonically increasing across thresholds
4. No missing values
5. Correct column names and ordering

---

## Reproducibility

The pipeline is fully deterministic provided the following remain unchanged:

- Trained model
- Encoder pipeline
- Feature schema
- Logit transformation parameters
- Input datasets

No retraining is required to reproduce final predictions.

---

## Key Technical Insights

1. Accurate household consumption prediction alone is insufficient.
2. Poverty curve calibration is critical for leaderboard performance.
3. Logit-space transformation significantly reduces poverty wMAPE.
4. Correct use of survey weights is essential.
5. Feature consistency between training and inference is mandatory.
6. Deterministic pipelines outperform manual experimentation.