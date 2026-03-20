from pathlib import Path
import json

from fastapi import FastAPI
from pydantic import create_model
import joblib
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd


ARTIFACT_DIR = Path("data/processed/artifacts")
EXPERIMENT_NAME = "fraud_detection"

# Step 1: Pehle artifacts load karo
scaler = joblib.load(ARTIFACT_DIR / "scaler.pkl")
with open(ARTIFACT_DIR / "feature_columns.json") as f:
    feature_cols = json.load(f)

fields = {col: (float, ...) for col in feature_cols if col in
          [f"V{i}" for i in range(1, 29)] + ["Amount"]}

# Time optional add karo
fields["Time"] = (float, 0.0)   # type: ignore # default 0 matlab midnight

TransactionInput = create_model("TransactionInput", **fields) # type: ignore

# Step 3: App banao
app = FastAPI(title="Fraud Detection API")

def load_latest_model():
    client = mlflow.tracking.MlflowClient() # pyright: ignore[reportPrivateImportUsage]
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(
            f"MLflow experiment '{EXPERIMENT_NAME}' not found. "
            "Run src/models/train.py first."
        )

    runs = client.search_runs(
        [experiment.experiment_id],
        order_by=["start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError(
            f"No MLflow runs found in experiment '{EXPERIMENT_NAME}'. "
            "Train and log a model first."
        )

    run_id = runs[0].info.run_id
    return mlflow.xgboost.load_model(f"runs:/{run_id}/model") # pyright: ignore[reportPrivateImportUsage]

@app.get("/health")  
def health():
        return {
                "status" : "ok",
                "model_loaded" : model is not None
                }


def engineer_inference_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    hour = (df["Time"] // 3600) % 24
    df["Hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["Hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["Is_night"] = ((hour >= 0) & (hour < 6)).astype(int)
    df["Amount_log"] = np.log1p(df["Amount"])
    df["Amount_sqrt"] = np.sqrt(df["Amount"])

    bins = [0, 1, 10, 50, 200, 500, 2000, np.inf]
    labels = [0, 1, 2, 3, 4, 5, 6]
    df["Amount_bin"] = (
        pd.cut(df["Amount"], bins=bins, labels=labels).astype(float).fillna(0).astype(int)
    )

    df = df.drop(columns=["Time"])
    return df


model = load_latest_model()


@app.post("/predict")
def predict(transaction: TransactionInput): # type: ignore
    input_dict = transaction.model_dump()
    df = pd.DataFrame([input_dict])
    df = engineer_inference_features(df)
    df = df[feature_cols]

    v_cols = [f"V{i}" for i in range(1, 29)]
    scale_cols = [c for c in v_cols + ["Amount", "Amount_log", "Amount_sqrt"] if c in df.columns]
    df[scale_cols] = scaler.transform(df[scale_cols])

    fraud_prob = model.predict_proba(df)[:, 1][0]

    if fraud_prob >= 0.7:
        decision = "DECLINE"
    elif fraud_prob >= 0.3:
        decision = "STEP_UP"
    else:
        decision = "APPROVE"

    return {
        "fraud_score": round(float(fraud_prob), 4),
        "decision": decision,
    }

from fastapi.staticfiles import StaticFiles

app.mount("/ui", StaticFiles(directory="frontend", html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
