from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from src.core.config import RATE_COLS, PCTS, Paths
from src.core.logging import get_logger
from src.io.csv_store import CSVStore
from src.poverty.rates import PovertyRatesComputer
from src.poverty.logit_transform import LogitCurveTransformer

logger = get_logger("inference")

ALPHA_FALLBACK = 0.8917
BETA_FALLBACK = 0.0002
GAMMA_FALLBACK = 0.0004

def load_logit_params(paths: Paths) -> tuple[float, float, float]:
    if paths.logit_params_csv.exists():
        df = pd.read_csv(paths.logit_params_csv)
        row = df.iloc[0]
        return float(row["alpha"]), float(row["beta"]), float(row["gamma"])
    return ALPHA_FALLBACK, BETA_FALLBACK, GAMMA_FALLBACK

def main() -> None:
    paths = Paths()
    store = CSVStore()

    SURVEY_COL = "num__survey_id"
    HHID_COL = "num__hhid"
    WEIGHT_COL = "num__weight"

    test_enc = store.read(paths.test_processed)

    for col in (SURVEY_COL, HHID_COL, WEIGHT_COL):
        if col not in test_enc.columns:
            raise ValueError(f"Processed test is missing required column: {col}")

    X = test_enc.drop(columns=[SURVEY_COL, HHID_COL, WEIGHT_COL]).to_numpy()

    model = joblib.load(paths.xgb_model)
    pred_log = model.predict(X)
    cons_pred = np.expm1(pred_log).astype(float)


    paths.outputs_dir.mkdir(parents=True, exist_ok=True)
    hh_out = pd.DataFrame({
        "survey_id": test_enc[SURVEY_COL].astype(float),
        "household_id": test_enc[HHID_COL],
        "per_capita_household_consumption": cons_pred,
    })
    hh_out.to_csv(paths.pred_household, index=False)
    logger.info("Wrote %s", paths.pred_household)

    thresholds = [float(c.split("_")[-1]) for c in RATE_COLS]
    rates_computer = PovertyRatesComputer(rate_cols=RATE_COLS, thresholds=thresholds)

    work = test_enc[[SURVEY_COL, WEIGHT_COL]].copy()
    work["consumption_pred"] = cons_pred

    raw_rates = rates_computer.compute_from_households(
        work, survey_col=SURVEY_COL, weight_col=WEIGHT_COL, cons_col="consumption_pred"
    ).rename(columns={SURVEY_COL: "survey_id"})

    # Logit curve transform
    alpha, beta, gamma = load_logit_params(paths)
    transformer = LogitCurveTransformer(rate_cols=list(RATE_COLS), pcts=np.asarray(PCTS, dtype=float))
    final_rates = transformer.transform(raw_rates, alpha, beta, gamma)

    final_rates.to_csv(paths.pred_distribution, index=False)
    logger.info("Wrote %s", paths.pred_distribution)

    vals = final_rates[list(RATE_COLS)].to_numpy(float)
    if (vals < -1e-9).any() or (vals > 1 + 1e-9).any():
        raise ValueError("Predicted poverty rates out of [0,1] bounds.")
    if (np.diff(vals, axis=1) < -1e-12).any():
        raise ValueError("Predicted poverty rates are not monotonic.")

    logger.info("Sanity checks passed.")

if __name__ == "__main__":
    main()
