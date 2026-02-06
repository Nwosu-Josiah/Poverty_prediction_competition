from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

EPS = 1e-6

def logit(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, EPS, 1 - EPS)
    return np.log(x / (1 - x))

def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))

def enforce_monotonic(r: np.ndarray) -> np.ndarray:
    return np.maximum.accumulate(r)

@dataclass(frozen=True)
class LogitCurveTransformer:
    rate_cols: list[str]
    pcts: np.ndarray

    def transform(self, df_rates: pd.DataFrame, alpha: float, beta: float, gamma: float) -> pd.DataFrame:
        rows = []
        for _, row in df_rates.iterrows():
            sid = float(row["survey_id"])
            r = row[self.rate_cols].to_numpy(float)
            z = logit(r)
            z2 = alpha * z + beta + gamma * (self.pcts - 0.4)
            r2 = np.clip(sigmoid(z2), 0, 1)
            r2 = enforce_monotonic(r2)
            out = {"survey_id": sid}
            out.update({c: float(v) for c, v in zip(self.rate_cols, r2)})
            rows.append(out)
        return pd.DataFrame(rows).sort_values("survey_id").reset_index(drop=True)
