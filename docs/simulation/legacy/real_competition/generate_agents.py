"""
generate_agents.py
------------------
Creates 20 participant agent directories under real_competition/agents/
Each directory has:
  - my_agent.py   (initialize + decide hooks)
  - <model>.pkl   (or .pt + _scaler.pkl for PyTorch)

Run this AFTER train_models.py.
"""

import os
import shutil

AGENTS_DIR = os.path.join(os.path.dirname(__file__), "agents")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(AGENTS_DIR, exist_ok=True)

def write_agent(team_name, script, model_files=None):
    """Write a team directory with my_agent.py + model file(s)."""
    team_dir = os.path.join(AGENTS_DIR, team_name)
    os.makedirs(team_dir, exist_ok=True)
    with open(os.path.join(team_dir, "my_agent.py"), "w", encoding="utf-8") as f:
        f.write(script)
    if model_files:
        for mf in model_files:
            src = os.path.join(MODELS_DIR, mf)
            dst = os.path.join(team_dir, mf)
            if os.path.exists(src):
                shutil.copy2(src, dst)
            else:
                print(f"  WARNING: model file not found: {src}")
    print(f"  Created: {team_name}")

# ── Standard sklearn/xgb/lgbm agent template ──────────────────────────────────
SKLEARN_TEMPLATE = """\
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
    model_path = os.path.join(os.path.dirname(__file__), "{model_file}")
    model = joblib.load(model_path)

def decide(state: dict) -> str:
    x = np.array([[state.get(f, 0.5) for f in FEATURES]], dtype=np.float32)
    pred = model.predict(x)[0]
    return "COOPERATE" if pred == 1 else "DEFECT"
"""

# ── PyTorch MLP agent template ────────────────────────────────────────────────
PYTORCH_TEMPLATE = """\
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
"""

# ══════════════════════════════════════════════════════════════════════════════
print("Generating 20 participant agent directories...\n")

# 1. XGBoost shallow
write_agent("participant_xgb_shallow",
    SKLEARN_TEMPLATE.format(model_file="xgb_shallow.pkl"), ["xgb_shallow.pkl"])

# 2. XGBoost deep
write_agent("participant_xgb_deep",
    SKLEARN_TEMPLATE.format(model_file="xgb_deep.pkl"), ["xgb_deep.pkl"])

# 3. XGBoost fast
write_agent("participant_xgb_fast",
    SKLEARN_TEMPLATE.format(model_file="xgb_fast.pkl"), ["xgb_fast.pkl"])

# 4. LightGBM default
write_agent("participant_lgbm_default",
    SKLEARN_TEMPLATE.format(model_file="lgbm_default.pkl"), ["lgbm_default.pkl"])

# 5. LightGBM deep
write_agent("participant_lgbm_deep",
    SKLEARN_TEMPLATE.format(model_file="lgbm_deep.pkl"), ["lgbm_deep.pkl"])

# 6. LightGBM fast
write_agent("participant_lgbm_fast",
    SKLEARN_TEMPLATE.format(model_file="lgbm_fast.pkl"), ["lgbm_fast.pkl"])

# 7. Random Forest shallow
write_agent("participant_rf_shallow",
    SKLEARN_TEMPLATE.format(model_file="rf_shallow.pkl"), ["rf_shallow.pkl"])

# 8. Random Forest deep
write_agent("participant_rf_deep",
    SKLEARN_TEMPLATE.format(model_file="rf_deep.pkl"), ["rf_deep.pkl"])

# 9. Random Forest fast
write_agent("participant_rf_fast",
    SKLEARN_TEMPLATE.format(model_file="rf_fast.pkl"), ["rf_fast.pkl"])

# 10. Gradient Boosting standard
write_agent("participant_gbm_standard",
    SKLEARN_TEMPLATE.format(model_file="gbm_standard.pkl"), ["gbm_standard.pkl"])

# 11. Gradient Boosting conservative
write_agent("participant_gbm_conservative",
    SKLEARN_TEMPLATE.format(model_file="gbm_conservative.pkl"), ["gbm_conservative.pkl"])

# 12. Logistic Regression L2
write_agent("participant_lr_l2",
    SKLEARN_TEMPLATE.format(model_file="lr_l2.pkl"), ["lr_l2.pkl"])

# 13. Logistic Regression L1
write_agent("participant_lr_l1",
    SKLEARN_TEMPLATE.format(model_file="lr_l1.pkl"), ["lr_l1.pkl"])

# 14. Decision Tree shallow
write_agent("participant_dt_shallow",
    SKLEARN_TEMPLATE.format(model_file="dt_shallow.pkl"), ["dt_shallow.pkl"])

# 15. Decision Tree deep
write_agent("participant_dt_deep",
    SKLEARN_TEMPLATE.format(model_file="dt_deep.pkl"), ["dt_deep.pkl"])

# 16. SVM RBF
write_agent("participant_svm_rbf",
    SKLEARN_TEMPLATE.format(model_file="svm_rbf.pkl"), ["svm_rbf.pkl"])

# 17. KNN k=7
write_agent("participant_knn_k7",
    SKLEARN_TEMPLATE.format(model_file="knn_k7.pkl"), ["knn_k7.pkl"])

# 18. Extra Trees
write_agent("participant_extra_trees",
    SKLEARN_TEMPLATE.format(model_file="extra_trees.pkl"), ["extra_trees.pkl"])

# 19. PyTorch MLP
write_agent("participant_mlp_torch",
    PYTORCH_TEMPLATE, ["mlp_torch.pt", "mlp_scaler.pkl"])

# 20. XGBoost with conservative cooperate-bias (higher threshold to defect)
CONSERVATIVE_XGB_TEMPLATE = """\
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
"""
write_agent("participant_xgb_conservative", CONSERVATIVE_XGB_TEMPLATE, ["xgb_shallow.pkl"])

print(f"\nDone! 20 agents created in: {os.path.abspath(AGENTS_DIR)}")
