from contextlib import asynccontextmanager

import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException

from src.predict import ModelPredictor
from src.schemas import PredictionResponse, TelcoCustomerInput


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open("config/config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    app.state.predictor = ModelPredictor(config)
    yield


app = FastAPI(title="Telco MonthlyCharges API", lifespan=lifespan)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict_charges(customers: list[TelcoCustomerInput]):
    if not customers:
        raise HTTPException(status_code=400, detail="Input list cannot be empty.")

    df = pd.DataFrame([c.model_dump() for c in customers])
    try:
        preds = app.state.predictor.predict(df)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return PredictionResponse(predicted_monthly_charges=preds, count=len(preds))
