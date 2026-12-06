"""FastAPI inference service. Loads the trained sklearn Pipeline once at startup."""
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", "/models/model.pkl"))


class PredictionRequest(BaseModel):
    instances: list[dict[str, Any]] = Field(min_length=1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model not found at {MODEL_PATH}; run the train service first")
    with MODEL_PATH.open("rb") as file:
        app.state.model = pickle.load(file)
    yield


app = FastAPI(title="Airbnb listing price predictor", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        frame = pd.DataFrame(request.instances)
        model = app.state.model
        expected = list(model.feature_names_in_)
        missing = [column for column in expected if column not in frame.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
        features = frame[expected]
        features = features.where(features.notna(), float("nan"))
        predictions = model.predict(features)
        return {"predictions": [round(float(value), 2) for value in predictions]}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
