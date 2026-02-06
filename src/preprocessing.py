from __future__ import annotations

from src.core.config import Paths
from src.core.logging import get_logger
from src.io.csv_store import CSVStore
from src.features.encoder import load_encoder

logger = get_logger("preprocessing")

REQUIRED_COMMON = ("survey_id", "hhid", "weight")

def _validate_common(df, name: str) -> None:
    missing = [c for c in REQUIRED_COMMON if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")

def main() -> None:
    paths = Paths()
    store = CSVStore()

    train = store.read(paths.train_raw)
    test = store.read(paths.test_raw)

    _validate_common(train, "train")
    _validate_common(test, "test")

    for df in (train, test):
        df["survey_id"] = df["survey_id"].astype(float)
        df["weight"] = df["weight"].astype(float)

    encoder = load_encoder(paths.encoder_pkl)
    logger.info("Encoder hook: %s", encoder.__class__.__name__)

    train_enc = encoder.transform(train)
    test_enc = encoder.transform(test)
    
    for col in REQUIRED_COMMON:
        if col not in train_enc.columns:
            train_enc[col] = train[col].values
        if col not in test_enc.columns:
            test_enc[col] = test[col].values

    store.write(train_enc, paths.train_processed)
    store.write(test_enc, paths.test_processed)
    logger.info("Wrote processed files to %s", paths.processed_dir)

if __name__ == "__main__":
    main()
