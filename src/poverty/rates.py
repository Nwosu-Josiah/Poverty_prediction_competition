from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import pandas as pd

@dataclass(frozen=True)
class PovertyRatesComputer:
    rate_cols: Sequence[str]
    thresholds: Sequence[float]

    def compute_from_households(self, df: pd.DataFrame, survey_col: str, weight_col: str, cons_col: str) -> pd.DataFrame:
        rows = []
        for sid, g in df.groupby(survey_col, sort=True):
            w = g[weight_col].astype(float).to_numpy()
            c = g[cons_col].astype(float).to_numpy()
            wsum = float(w.sum())
            if wsum <= 0:
                raise ValueError(f"Non-positive total weight for survey_id={sid}")
            rates = [(w[c < t].sum() / wsum) for t in self.thresholds]
            row = {"survey_id": float(sid)}
            row.update({name: float(val) for name, val in zip(self.rate_cols, rates)})
            rows.append(row)
        return pd.DataFrame(rows).sort_values("survey_id").reset_index(drop=True)
