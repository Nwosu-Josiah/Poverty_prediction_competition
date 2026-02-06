from __future__ import annotations
from pathlib import Path
import pandas as pd

class CSVStore:
    def read(self, path: Path) -> pd.DataFrame:
        return pd.read_csv(path)

    def write(self, df: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
