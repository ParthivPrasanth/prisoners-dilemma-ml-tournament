"""
finish_training.py — trains teams 15–20 (the ones that failed in the main run).
Run: python scripts/finish_training.py
"""
import os, sys, warnings, pickle
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

DATASET  = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'starter_kit', 'training_data.csv'))
SUBS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'submissions'))
FEATURES = [
    'aggression_score', 'cooperation_trend', 'volatility', 'noisy_reputation',
    'opponent_energy', 'round', 'rounds_remaining', 'resource_percentile'
]

SKLEARN_TEMPLATE = """\"""
{team} -- Participant Agent
Model: {model_type}
Trained on: starter_kit/training_data.csv (54,000 rows)
\"\"\"
model = None

def initialize():
    global model
    import pickle, os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")
    with open(path, "rb") as f:
        model = pickle.load(f)

_FEATURES = [
    'aggression_score', 'cooperation_trend', 'volatility', 'noisy_reputation',
    'opponent_energy', 'round', 'rounds_remaining', 'resource_percentile'
]

def decide(state: dict) -> str:
    import numpy as np
    X = np.array([[state.get(k, 0) for k in _FEATURES]])
    pred = model.predict(X)[0]
    return "COOPERATE" if pred == 1 else "DEFECT"
"""

PYTORCH_TEMPLATE = """\"""
{team} -- Participant Agent
Model: PyTorch Neural Network (3-layer: 8->64->32->2)
Trained on: starter_kit/training_data.csv (54,000 rows)
\"\"\"
model  = None
scaler = None

def initialize():
    global model, scaler
    import torch, torch.nn as nn, pickle, os
    base = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    net = nn.Sequential(
        nn.Linear(8, 64), nn.ReLU(),
        nn.Linear(64, 32), nn.ReLU(),
        nn.Linear(32, 2)
    )
    net.load_state_dict(torch.load(os.path.join(base, "model.pt"), map_location="cpu"))
    net.eval()
    model = net

_FEATURES = [
    'aggression_score', 'cooperation_trend', 'volatility', 'noisy_reputation',
    'opponent_energy', 'round', 'rounds_remaining', 'resource_percentile'
]

def decide(state: dict) -> str:
    import numpy as np, torch
    X = np.array([[state.get(k, 0) for k in _FEATURES]], dtype=np.float32)
    X_s = scaler.transform(X)
    with torch.no_grad():
        out  = model(torch.tensor(X_s, dtype=torch.float32))
        pred = out.argmax(dim=1).item()
    return "COOPERATE" if pred == 1 else "DEFECT"
"""


def save_agent(team, model_type, model, Xtr, ytr):
    d = os.path.join(SUBS_DIR, team)
    os.makedirs(d, exist_ok=True)
    print(f"  Fitting {team} ...", end=" ", flush=True)
    model.fit(Xtr, ytr)
    acc = model.score(Xtr, ytr)
    print(f"train_acc={acc:.3f}")
    with open(os.path.join(d, "model.pkl"), "wb") as f:
        pickle.dump(model, f)
    with open(os.path.join(d, "my_agent.py"), "w", encoding="utf-8") as f:
        f.write(SKLEARN_TEMPLATE.format(team=team, model_type=model_type))


def save_pytorch(team, Xtr, ytr):
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    from sklearn.preprocessing import StandardScaler

    d = os.path.join(SUBS_DIR, team)
    os.makedirs(d, exist_ok=True)
    print(f"  Fitting {team} (PyTorch) ...", end=" ", flush=True)

    scaler = StandardScaler()
    X_s = scaler.fit_transform(Xtr).astype(np.float32)
    y_t = ytr.astype(np.int64)

    ds     = TensorDataset(torch.tensor(X_s), torch.tensor(y_t))
    loader = DataLoader(ds, batch_size=512, shuffle=True)

    net = nn.Sequential(
        nn.Linear(8, 64), nn.ReLU(),
        nn.Linear(64, 32), nn.ReLU(),
        nn.Linear(32, 2)
    )
    opt     = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(20):
        for Xb, yb in loader:
            opt.zero_grad()
            loss_fn(net(Xb), yb).backward()
            opt.step()

    with torch.no_grad():
        preds = net(torch.tensor(X_s)).argmax(dim=1).numpy()
    print(f"train_acc={(preds == y_t).mean():.3f}")

    torch.save(net.state_dict(), os.path.join(d, "model.pt"))
    with open(os.path.join(d, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(d, "my_agent.py"), "w", encoding="utf-8") as f:
        f.write(PYTORCH_TEMPLATE.format(team=team))


class ManualEnsemble:
    """Module-level ensemble so pickle can serialize it."""
    def __init__(self):
        from xgboost import XGBClassifier
        from lightgbm import LGBMClassifier
        from sklearn.ensemble import RandomForestClassifier
        self.models = [
            XGBClassifier(n_estimators=200, max_depth=6, random_state=42,
                          eval_metric='logloss', verbosity=0),
            LGBMClassifier(n_estimators=200, random_state=42, verbosity=-1),
            RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        ]
    def fit(self, X, y):
        for m in self.models: m.fit(X, y)
        return self
    def predict(self, X):
        preds = np.array([m.predict(X) for m in self.models])
        return np.apply_along_axis(
            lambda row: np.bincount(row.astype(int)).argmax(), axis=0, arr=preds)
    def score(self, X, y):
        return (self.predict(X) == y).mean()


def main():
    df = pd.read_csv(DATASET)
    X  = df[FEATURES].values
    y  = (df['optimal_response'] == 'COOPERATE').astype(int).values

    late_mask = df['rounds_remaining'] < 150
    X_late = df.loc[late_mask, FEATURES].values
    y_late = (df.loc[late_mask, 'optimal_response'] == 'COOPERATE').astype(int).values

    from sklearn.ensemble import AdaBoostClassifier
    from sklearn.neural_network import MLPClassifier
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier

    print("=== Finishing remaining 6 ML agents (15-20) ===")

    # 15
    save_agent("team_ML_15_AdaBoost", "AdaBoostClassifier (100)",
        AdaBoostClassifier(n_estimators=100, random_state=42), X, y)

    # 16
    save_agent("team_ML_16_MLP_Small", "MLPClassifier (100->50)",
        MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=300,
                      random_state=42, early_stopping=True), X, y)

    # 17
    save_agent("team_ML_17_MLP_Large", "MLPClassifier (200->100->50)",
        MLPClassifier(hidden_layer_sizes=(200, 100, 50), max_iter=500,
                      random_state=42, early_stopping=True), X, y)

    # 18 PyTorch
    save_pytorch("team_ML_18_PyTorch_NN", X, y)

    # 19 Late-game specialist
    save_agent("team_ML_19_LateGame_XGB", "XGBoost (late-game subset only)",
        XGBClassifier(n_estimators=200, max_depth=6, random_state=42,
                      eval_metric='logloss', verbosity=0), X_late, y_late)

    # 20 Manual ensemble — save 3 sub-models separately so pickling works in sandbox
    print("  Fitting team_ML_20_Ensemble (XGB+LGB+RF) ...", end=" ", flush=True)
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier

    xgb_m = XGBClassifier(n_estimators=200, max_depth=6, random_state=42,
                           eval_metric='logloss', verbosity=0)
    lgb_m = LGBMClassifier(n_estimators=200, random_state=42, verbosity=-1)
    rf_m  = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    xgb_m.fit(X, y); lgb_m.fit(X, y); rf_m.fit(X, y)
    acc = (np.array([xgb_m.predict(X), lgb_m.predict(X), rf_m.predict(X)]).sum(axis=0) > 1.5).mean()
    print(f"train_acc={acc:.3f}")

    d20 = os.path.join(SUBS_DIR, "team_ML_20_Ensemble")
    os.makedirs(d20, exist_ok=True)
    for fname, mdl in [("xgb.pkl", xgb_m), ("lgb.pkl", lgb_m), ("rf.pkl", rf_m)]:
        with open(os.path.join(d20, fname), "wb") as f:
            pickle.dump(mdl, f)

    with open(os.path.join(d20, "my_agent.py"), "w", encoding="utf-8") as f:
        f.write("""\
\"\"\"
team_ML_20_Ensemble -- Participant Agent
Model: Manual Ensemble (XGB + LGB + RF majority vote)
Trained on: starter_kit/training_data.csv (54,000 rows)
\"\"\"
_xgb = _lgb = _rf = None

def initialize():
    global _xgb, _lgb, _rf
    import pickle, os
    base = os.path.dirname(os.path.abspath(__file__))
    for attr, fname in [('_xgb', 'xgb.pkl'), ('_lgb', 'lgb.pkl'), ('_rf', 'rf.pkl')]:
        with open(os.path.join(base, fname), "rb") as f:
            globals()[attr] = pickle.load(f)

_FEATURES = [
    'aggression_score', 'cooperation_trend', 'volatility', 'noisy_reputation',
    'opponent_energy', 'round', 'rounds_remaining', 'resource_percentile'
]

def decide(state: dict) -> str:
    import numpy as np
    X = np.array([[state.get(k, 0) for k in _FEATURES]])
    votes = int(_xgb.predict(X)[0]) + int(_lgb.predict(X)[0]) + int(_rf.predict(X)[0])
    return "COOPERATE" if votes >= 2 else "DEFECT"
""")

    # Final check
    all_teams = sorted([d for d in os.listdir(SUBS_DIR) if d.startswith("team_")])
    print(f"\n=== All agents in submissions/ ({len(all_teams)} total) ===")
    ml = [t for t in all_teams if t.startswith("team_ML")]
    h  = [t for t in all_teams if t.startswith("team_H")]
    print(f"  ML agents:        {len(ml)}/20")
    print(f"  Heuristic agents: {len(h)}/10")
    print(f"  Total:            {len(all_teams)}/30")


if __name__ == "__main__":
    main()
