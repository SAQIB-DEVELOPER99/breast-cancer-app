"""API that serves breast cancer predictions."""
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, NonNegativeFloat

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.pkl"
bundle = joblib.load(MODEL_PATH)
model, columns = bundle["model"], bundle["columns"]

app = FastAPI(title="Breast Cancer Prediction API")


class PatientData(BaseModel):
    features: dict[str, NonNegativeFloat]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/features")
def features():
    return {"features": columns}


@app.post("/predict")
def predict(data: PatientData):
    missing = [c for c in columns if c not in data.features]
    if missing:
        raise HTTPException(422, f"Missing features: {missing}")

    row = pd.DataFrame([data.features])[columns]
    probability = float(model.predict_proba(row)[0, 1])
    label = "Malignant" if probability >= 0.5 else "Benign"
    return {"prediction": label, "malignant_probability": round(probability, 4)}