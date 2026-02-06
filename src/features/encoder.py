from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol

import numpy as np
import pandas as pd
import joblib

class Encoder(Protocol):
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...

@dataclass
class IdentityEncoder:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

@dataclass
class SklearnEncoderWrapper:
    """Wrap a fitted sklearn transformer saved from training (ColumnTransformer/Pipeline/etc.)."""
    transformer: Any
    feature_names_: Optional[list[str]] = None

    def _feature_names(self) -> Optional[list[str]]:
        if hasattr(self.transformer, "get_feature_names_out"):
            try:
                return list(self.transformer.get_feature_names_out())
            except Exception:
                return None
        return None

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self.transformer.transform(df)
        if not isinstance(X, np.ndarray):
            X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)

        names = self._feature_names()
        if names and len(names) == X.shape[1]:
            return pd.DataFrame(X, columns=names)

        # If we cannot recover names, return numeric columns with stable naming.
        cols = [f"f_{i}" for i in range(X.shape[1])]
        return pd.DataFrame(X, columns=cols)

def load_encoder(path: Path) -> Encoder:
    if path.exists():
        return SklearnEncoderWrapper(joblib.load(path))
    return IdentityEncoder()
