import os
from pathlib import Path
import pickle
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, FiniteFloat

MODEL_PATH = Path(os.getenv("MODEL_PATH", "/artifacts/model.pkl"))

@asynccontextmanager
async def lifespan(app):
    with MODEL_PATH.open("rb") as file:
        app.state.model = pickle.load(file)
    yield

app = FastAPI(title="Price prediction API", lifespan=lifespan)

class ListingInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    latitude: FiniteFloat
    longitude: FiniteFloat
    accommodates: int
    bathrooms: FiniteFloat | None
    bedrooms: FiniteFloat | None
    beds: FiniteFloat | None
    minimum_nights: FiniteFloat | None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str

class PredictionOutput(BaseModel):
    price: float

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}

@app.post("/predict", response_model=PredictionOutput)
def predict(data: ListingInput):
    df = pd.DataFrame([data.model_dump()])
    result = app.state.model.predict(df)
    return {"price": float(result[0])}