"""FastAPI service that loads the trained model and returns predictions."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, validator
import joblib
import numpy as np
from pathlib import Path

MODEL_FILE = Path(__file__).parent / "models" / "goog_linear_regression.pkl"

app = FastAPI(title="Google Stock Predictor", version="0.1")


class PredictRequest(BaseModel):
    recent_closes: list[float]

    @validator("recent_closes")
    def check_non_empty(cls, v):
        if not v:
            raise ValueError("recent_closes must contain at least one entry")
        return v


class PredictResponse(BaseModel):
    predicted_close: float


@app.on_event("startup")
def load_model():
    if not MODEL_FILE.exists():
        raise RuntimeError("Model file not found. Train the model with train_model.py first.")
    app.state.model = joblib.load(MODEL_FILE)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    arr = np.array(req.recent_closes, dtype=float).reshape(1, -1)
    try:
        pred = app.state.model.predict(arr)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return PredictResponse(predicted_close=float(pred[0]))


@app.get("/health")
def health():
    return {"status": "ok"}
