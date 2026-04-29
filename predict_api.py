from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

# ✅ allow browser requests from Spring Boot frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080",
        "http://127.0.0.1:8080"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model
model = joblib.load("isolation_forest_model.pkl")

class MetricInput(BaseModel):
    cpuUsage: float
    memoryUsage: float
    latency: float
    errorRate: float

@app.get("/")
def home():
    return {"message": "ML Anomaly Detection API is running"}

@app.post("/predict")
def predict(metric: MetricInput):
    input_data = pd.DataFrame([{
        "cpu_usage": metric.cpuUsage,
        "memory_usage": metric.memoryUsage,
        "latency": metric.latency,
        "error_rate": metric.errorRate
    }])

    prediction = model.predict(input_data)[0]
    score = model.decision_function(input_data)[0]

    return {
        "anomaly": True if prediction == -1 else False,
        "score": float(score)
    }