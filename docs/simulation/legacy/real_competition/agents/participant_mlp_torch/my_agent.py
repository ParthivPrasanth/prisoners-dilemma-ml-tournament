import os
import numpy as np
import torch
import torch.nn as nn
import joblib

model = None
scaler = None

FEATURES = [
    "aggression_score",
    "cooperation_trend",
    "volatility",
    "noisy_reputation",
    "opponent_energy",
    "round",
    "resource_percentile",
]

class MLP(nn.Module):
    def __init__(self, input_dim=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)

def initialize():
    global model, scaler
    base = os.path.dirname(__file__)
    scaler = joblib.load(os.path.join(base, "mlp_scaler.pkl"))
    model = MLP(input_dim=7)
    model.load_state_dict(
        torch.load(os.path.join(base, "mlp_torch.pt"), map_location="cpu")
    )
    model.eval()

def decide(state: dict) -> str:
    x_raw = np.array([[state.get(f, 0.5) for f in FEATURES]], dtype=np.float32)
    x_scaled = scaler.transform(x_raw)
    tensor = torch.tensor(x_scaled, dtype=torch.float32)
    with torch.no_grad():
        prob = model(tensor).item()
    return "COOPERATE" if prob >= 0.5 else "DEFECT"
