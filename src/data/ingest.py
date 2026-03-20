import pandas as pd
import numpy as np
import logging
import json
from pathlib import Path
from sklearn.preprocessing import RobustScaler
import joblib

import sys
sys.path.insert(0, ".")
from src.data.validate import validate_raw_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

RAW_PATH      = Path("data/raw/creditcard.csv")
PROCESSED_DIR = Path("data/processed")
ARTIFACT_DIR  = Path("data/processed/artifacts")


def load_and_validate() -> pd.DataFrame:
    logger.info("Step 1/4: Load + Validate")
    df = validate_raw_data(str(RAW_PATH))
    logger.info(f"  Shape: {df.shape} | Fraud: {df['Class'].mean():.4%}")
    return df


def engineer_base_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Step 2/4: Feature Engineering")
    df = df.copy()

    # Time -> hour -> cyclic encoding
    df["Hour"]     = (df["Time"] // 3600) % 24
    df["Hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
    df["Hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24)
    df["Is_night"] = ((df["Hour"] >= 0) & (df["Hour"] < 6)).astype(int)

    # Amount transforms
    df["Amount_log"]  = np.log1p(df["Amount"])
    df["Amount_sqrt"] = np.sqrt(df["Amount"])

    # Amount bins (business logic: each range has different fraud profiles)
    bins   = [0, 1, 10, 50, 200, 500, 2000, np.inf]
    labels = [0, 1, 2, 3, 4, 5, 6]
    df["Amount_bin"] = pd.cut(
        df["Amount"], bins=bins, labels=labels
    ).astype(float).fillna(0).astype(int)

    # Drop raw Time and Hour (replaced by engineered versions)
    df.drop(columns=["Time", "Hour"], inplace=True)

    logger.info(f"  Features after engineering: {df.shape[1]} columns")
    return df


def temporal_split(df):
    logger.info("Step 3/4: Temporal Split (70 / 15 / 15)")
    df = df.reset_index(drop=True)
    n  = len(df)

    train_end = int(n * 0.70)
    val_end   = int(n * 0.85)

    train = df.iloc[:train_end].copy()
    val   = df.iloc[train_end:val_end].copy()
    test  = df.iloc[val_end:].copy()

    for name, split in [("Train", train), ("Val", val), ("Test", test)]:
        logger.info(
            f"  {name}: {len(split):,} rows | "
            f"Fraud: {split['Class'].mean():.4%} "
            f"({split['Class'].sum()} fraud txns)"
        )
    return train, val, test


def scale_features(train, val, test):
    logger.info("Step 4/4: Feature Scaling")
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    v_cols      = [f"V{i}" for i in range(1, 29)]
    amount_cols = ["Amount", "Amount_log", "Amount_sqrt"]
    scale_cols  = [c for c in v_cols + amount_cols if c in train.columns]

    # FIT on train only - prevents test distribution leaking into scaler
    scaler = RobustScaler()
    train[scale_cols] = scaler.fit_transform(train[scale_cols])
    val[scale_cols]   = scaler.transform(val[scale_cols])   # transform only
    test[scale_cols]  = scaler.transform(test[scale_cols])  # transform only

    # Save scaler so the API can use it for inference
    joblib.dump(scaler, ARTIFACT_DIR / "scaler.pkl")
    logger.info(f"  Scaler saved.")

    # Save feature column order for serving alignment
    feature_cols = [c for c in train.columns if c != "Class"]
    with open(ARTIFACT_DIR / "feature_columns.json", "w") as f:
        json.dump(feature_cols, f, indent=2)
    logger.info(f"  Feature columns ({len(feature_cols)}) saved.")

    return train, val, test


def save_splits(train, val, test):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    val.to_parquet(PROCESSED_DIR   / "val.parquet",   index=False)
    test.to_parquet(PROCESSED_DIR  / "test.parquet",  index=False)

    meta = {
        "train_rows":       len(train),
        "val_rows":         len(val),
        "test_rows":        len(test),
        "train_fraud_rate": float(train["Class"].mean()),
        "val_fraud_rate":   float(val["Class"].mean()),
        "test_fraud_rate":  float(test["Class"].mean()),
        "n_features":       int(train.shape[1] - 1),
    }
    with open(PROCESSED_DIR / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"Splits saved. Metadata: {meta}")


def run_pipeline():
    logger.info("=" * 55)
    logger.info("  FRAUD DETECTION DATA PIPELINE")
    logger.info("=" * 55)
    df               = load_and_validate()
    df               = engineer_base_features(df)
    train, val, test = temporal_split(df)
    train, val, test = scale_features(train, val, test)
    save_splits(train, val, test)
    logger.info("=" * 55)
    logger.info("  PIPELINE COMPLETE")
    logger.info("=" * 55)
    return train, val, test


if __name__ == "__main__":
    run_pipeline()