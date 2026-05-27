from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import joblib
import pandas as pd
import os
import time
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("mlops_api")

app = FastAPI(title="Heart Disease Prediction API")

# Load model
MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")
try:
    model = joblib.load(MODEL_PATH)
    logger.info(f"Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    model = None

# Prometheus metrics
REQUEST_COUNT = Counter(
    "api_request_count",
    "Total number of requests",
    ["endpoint", "method", "status_code"],
)
REQUEST_LATENCY = Histogram(
    "api_request_latency_seconds", "Request latency", ["endpoint"]
)
PREDICTION_COUNTER = Counter(
    "api_predictions_total", "Total predictions made", ["prediction_class"]
)


class PatientData(BaseModel):
    age: float
    sex: int
    cp: int
    trestbps: float
    chol: float
    fbs: int
    restecg: int
    thalach: float
    exang: int
    oldpeak: float
    slope: int
    ca: float
    thal: float


class PredictionResponse(BaseModel):
    prediction: int
    confidence: float


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    latency = time.time() - start_time

    endpoint = request.url.path
    # Only track latency for API endpoints
    if endpoint in ["/predict", "/health"]:
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(latency)
        REQUEST_COUNT.labels(
            endpoint=endpoint, method=request.method, status_code=response.status_code
        ).inc()

    return response


@app.get("/health")
def health_check():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse)
def predict(data: PatientData):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Convert input to DataFrame matching model features
        input_data = pd.DataFrame([data.dict()])

        # Make prediction
        prediction = int(model.predict(input_data)[0])
        confidence = float(model.predict_proba(input_data)[0].max())

        # Log prediction
        PREDICTION_COUNTER.labels(prediction_class=str(prediction)).inc()
        logger.info(f"Prediction made: {prediction} with confidence {confidence:.4f}")

        return PredictionResponse(prediction=prediction, confidence=confidence)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
