
from functools import lru_cache
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "outputs" / "model.joblib"

SPECIES = {
    0: "setosa",
    1: "versicolor",
    2: "virginica",
}

app = FastAPI(
    title="Iris Classifier API",
    description="API for predicting Iris flower species using a trained ML model.",
    version="1.0.0",
)


class IrisInput(BaseModel):
    features: list[float] = Field(
        min_length=4,
        max_length=4,
        description="Sepal length, sepal width, petal length, petal width",
        examples=[[5.1, 3.5, 1.4, 0.2]],
    )


class IrisPrediction(BaseModel):
    prediction: str
    class_id: int


@lru_cache(maxsize=1)
def load_model():
    """Load the trained model once and cache it."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    """Check API and model availability."""
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model is not available",
        )

    return {"status": "ok", "model": "available"}


@app.post("/predict", response_model=IrisPrediction)
def predict(data: IrisInput):
    """Predict the Iris species from four flower measurements."""
    try:
        model = load_model()
        prediction = int(model.predict([data.features])[0])

        return IrisPrediction(
            prediction=SPECIES[prediction],
            class_id=prediction,
        )

    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
