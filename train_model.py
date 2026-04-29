import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_csv("metrics_data.csv")

# Build pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", IsolationForest(
        n_estimators=200,
        contamination=0.1,
        random_state=42
    ))
])

# Train
pipeline.fit(data)

# Save pipeline
joblib.dump(pipeline, "isolation_forest_model.pkl")

print("Improved model trained and saved successfully.")