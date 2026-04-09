import joblib
import numpy as np
import os

model = None

FEATURES = [
    "aggression_score",
    "cooperation_trend",
    "volatility",
    "noisy_reputation",
    "opponent_energy",
    "round",
    "resource_percentile",
]

def initialize():
    global model
    model_path = os.path.join(os.path.dirname(__file__), "gbm_conservative.pkl")
    model = joblib.load(model_path)

def decide(state: dict) -> str:
    x = np.array([[state.get(f, 0.5) for f in FEATURES]], dtype=np.float32)
    pred = model.predict(x)[0]
    return "COOPERATE" if pred == 1 else "DEFECT"
