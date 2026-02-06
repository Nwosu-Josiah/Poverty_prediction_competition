from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

# Poverty rate columns required for submission (order matters)
RATE_COLS: Sequence[str] = (
    "pct_hh_below_3.17","pct_hh_below_3.94","pct_hh_below_4.60","pct_hh_below_5.26",
    "pct_hh_below_5.88","pct_hh_below_6.47","pct_hh_below_7.06","pct_hh_below_7.70",
    "pct_hh_below_8.40","pct_hh_below_9.13","pct_hh_below_9.87","pct_hh_below_10.70",
    "pct_hh_below_11.62","pct_hh_below_12.69","pct_hh_below_14.03","pct_hh_below_15.64",
    "pct_hh_below_17.76","pct_hh_below_20.99","pct_hh_below_27.37",
)

# Ventile positions corresponding to RATE_COLS
PCTS: Sequence[float] = (
    0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,
    0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95
)

@dataclass(frozen=True)
class Paths:
    # Base dirs
    data_dir: Path = Path("data")
    processed_dir: Path = Path("data/processed")
    models_dir: Path = Path("models")
    outputs_dir: Path = Path("outputs")

    # Raw / processed data
    train_raw: Path = Path("data/train.csv")
    test_raw: Path = Path("data/test.csv")
    train_processed: Path = Path("data/processed/train_processed.csv")
    test_processed: Path = Path("data/processed/test_processed.csv")

    # Saved artifacts (you already have these)
    xgb_model: Path = Path("models/xgboost_model.joblib")
    features_pkl: Path = Path("models/features.pkl")
    encoder_pkl: Path = Path("models/encoder.joblib")  # optional but recommended

    # Optional: params file (alpha,beta,gamma). If absent, inference uses hard-coded constants.
    logit_params_csv: Path = Path("models/logit_params.csv")

    # Outputs
    pred_household: Path = Path("outputs/predicted_household_consumption.csv")
    pred_distribution: Path = Path("outputs/predicted_poverty_distribution.csv")
