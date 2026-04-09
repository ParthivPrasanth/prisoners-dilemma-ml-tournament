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
    model_path = os.path.join(os.path.dirname(__file__), "xgb_shallow.pkl")
    model = joblib.load(model_path)

def decide(state: dict) -> str:
    # Use predict_proba and only defect if model is very confident (>60%)
    x = np.array([[state.get(f, 0.5) for f in FEATURES]], dtype=np.float32)
    proba = model.predict_proba(x)[0]  # [P(DEFECT), P(COOPERATE)]
    cooperate_prob = proba[1]
    # Conservative: cooperate unless strongly predicted to defect
    return "COOPERATE" if cooperate_prob >= 0.4 else "DEFECT"
