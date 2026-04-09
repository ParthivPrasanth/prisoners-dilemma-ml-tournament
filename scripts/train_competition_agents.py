"""
train_competition_agents.py
============================
Trains 20 ML models on starter_kit/training_data.csv.
Creates complete submission directories under submissions/ for each model.

Run: python scripts/train_competition_agents.py
"""
import os
import sys
import pickle
import json
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# ── Paths ────────────────────────────────────────────────────────────────────
DATASET  = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'starter_kit', 'training_data.csv'))
SUBS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'submissions'))
FEATURES = [
    'aggression_score', 'cooperation_trend', 'volatility', 'noisy_reputation',
    'opponent_energy', 'round', 'rounds_remaining', 'resource_percentile'
]


# ── Agent file templates ──────────────────────────────────────────────────────
SKLEARN_TEMPLATE = '''"""
{team} — Participant Agent
Model: {model_type}
Trained on: starter_kit/training_data.csv (54,000 rows)
"""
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
'''

PYTORCH_TEMPLATE = '''"""
{team} — Participant Agent
Model: PyTorch Neural Network (3-layer: 8→64→32→2)
Trained on: starter_kit/training_data.csv (54,000 rows)
"""
model  = None
scaler = None

def initialize():
    global model, scaler
    import torch
    import torch.nn as nn
    import pickle, os

    base = os.path.dirname(os.path.abspath(__file__))

    # Load StandardScaler fitted during training
    with open(os.path.join(base, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)

    # Re-create exact architecture then load weights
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
'''


# ── Helpers ───────────────────────────────────────────────────────────────────
def save_sklearn_agent(team: str, model_type: str, model, X_train, y_train):
    """Fit model, save pkl, write my_agent.py for a sklearn agent."""
    team_dir = os.path.join(SUBS_DIR, team)
    os.makedirs(team_dir, exist_ok=True)

    print(f"  Fitting {team} ...", end=" ", flush=True)
    model.fit(X_train, y_train)
    print(f"train_acc={model.score(X_train, y_train):.3f}")

    with open(os.path.join(team_dir, "model.pkl"), "wb") as f:
        pickle.dump(model, f)

    with open(os.path.join(team_dir, "my_agent.py"), "w", encoding="utf-8") as f:
        f.write(SKLEARN_TEMPLATE.format(team=team, model_type=model_type))

    return model.score(X_train, y_train)


def save_pytorch_agent(team: str, X_train, y_train):
    """Train a PyTorch net, save model.pt + scaler.pkl, write my_agent.py."""
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    from sklearn.preprocessing import StandardScaler

    team_dir = os.path.join(SUBS_DIR, team)
    os.makedirs(team_dir, exist_ok=True)
    print(f"  Fitting {team} (PyTorch) ...", end=" ", flush=True)

    # Scale features
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_train).astype(np.float32)
    y_np = y_train.astype(np.int64)

    # DataLoader
    ds     = TensorDataset(torch.tensor(X_s), torch.tensor(y_np))
    loader = DataLoader(ds, batch_size=512, shuffle=True)

    # Model
    net = nn.Sequential(
        nn.Linear(8, 64), nn.ReLU(),
        nn.Linear(64, 32), nn.ReLU(),
        nn.Linear(32, 2)
    )
    opt  = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    # Train 20 epochs
    for _ in range(20):
        for Xb, yb in loader:
            opt.zero_grad()
            loss_fn(net(Xb), yb).backward()
            opt.step()

    # Eval
    with torch.no_grad():
        preds = net(torch.tensor(X_s)).argmax(dim=1).numpy()
    acc = (preds == y_np).mean()
    print(f"train_acc={acc:.3f}")

    # Save
    torch.save(net.state_dict(), os.path.join(team_dir, "model.pt"))
    with open(os.path.join(team_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(team_dir, "my_agent.py"), "w", encoding="utf-8") as f:
        f.write(PYTORCH_TEMPLATE.format(team=team))


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    import warnings
    warnings.filterwarnings('ignore')   # suppress sklearn 1.8 deprecation warnings

    print(f"Loading dataset: {DATASET}")
    df = pd.read_csv(DATASET)
    print(f"  Rows: {len(df):,}  |  Label dist: {df['optimal_response'].value_counts().to_dict()}")

    X = df[FEATURES].values
    y = (df['optimal_response'] == 'COOPERATE').astype(int).values

    # Subset for SVM (O(n²) training — use 10k sample)
    idx_svm = np.random.RandomState(42).choice(len(X), 10_000, replace=False)
    X_svm, y_svm = X[idx_svm], y[idx_svm]

    # Late-game subset for team 19
    late_mask = df['rounds_remaining'] < 150
    X_late = df.loc[late_mask, FEATURES].values
    y_late = (df.loc[late_mask, 'optimal_response'] == 'COOPERATE').astype(int).values
    print(f"  Late-game subset (<150 rounds_remaining): {len(X_late):,} rows")

    print(f"\nCreating submission directories under: {SUBS_DIR}")
    os.makedirs(SUBS_DIR, exist_ok=True)

    # ── Import all sklearn models ─────────────────────────────────────────────
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                                   ExtraTreesClassifier, AdaBoostClassifier,
                                   VotingClassifier)
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.neural_network import MLPClassifier

    print("\n=== Training 20 ML Models ===")

    # 1. XGBoost Classic
    save_sklearn_agent("team_ML_01_XGB_Classic", "XGBoost (Classic)",
        XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                      random_state=42, eval_metric='logloss', verbosity=0), X, y)

    # 2. XGBoost Deep
    save_sklearn_agent("team_ML_02_XGB_Deep", "XGBoost (Deep, depth=8)",
        XGBClassifier(n_estimators=200, max_depth=8, colsample_bytree=0.8,
                      subsample=0.8, random_state=42, eval_metric='logloss', verbosity=0), X, y)

    # 3. XGBoost Low LR (slow learner)
    save_sklearn_agent("team_ML_03_XGB_LowLR", "XGBoost (LR=0.01, n=500)",
        XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.01,
                      random_state=42, eval_metric='logloss', verbosity=0), X, y)

    # 4. LightGBM Default
    save_sklearn_agent("team_ML_04_LGB_Default", "LightGBM (Default)",
        LGBMClassifier(n_estimators=200, random_state=42, verbosity=-1), X, y)

    # 5. LightGBM Deep
    save_sklearn_agent("team_ML_05_LGB_Deep", "LightGBM (num_leaves=63)",
        LGBMClassifier(n_estimators=300, num_leaves=63, random_state=42, verbosity=-1), X, y)

    # 6. Random Forest 100
    save_sklearn_agent("team_ML_06_RF_100", "RandomForest (100 trees)",
        RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1), X, y)

    # 7. Random Forest 200
    save_sklearn_agent("team_ML_07_RF_200", "RandomForest (200t, min_split=5)",
        RandomForestClassifier(n_estimators=200, min_samples_split=5,
                               max_features=0.5, random_state=42, n_jobs=-1), X, y)

    # 8. Gradient Boosting sklearn
    save_sklearn_agent("team_ML_08_GBM_Sklearn", "GradientBoosting (sklearn)",
        GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42), X, y)

    # 9. Logistic Regression L2 (default — no penalty kwarg needed in sklearn 1.8)
    save_sklearn_agent("team_ML_09_LR_L2", "LogisticRegression (L2)",
        LogisticRegression(C=1.0, max_iter=1000, random_state=42), X, y)

    # 10. Logistic Regression L1 (liblinear supports L1 natively)
    save_sklearn_agent("team_ML_10_LR_L1", "LogisticRegression (L1, liblinear)",
        LogisticRegression(C=0.5, solver='liblinear', max_iter=1000, random_state=42), X, y)

    # 11. SVM RBF (10k sample — O(n²) training)
    save_sklearn_agent("team_ML_11_SVM_RBF", "SVC (RBF, 10k sample)",
        SVC(kernel='rbf', C=1.0, probability=False, random_state=42), X_svm, y_svm)

    # 12. Decision Tree Shallow
    save_sklearn_agent("team_ML_12_DT_Shallow", "DecisionTree (depth=3)",
        DecisionTreeClassifier(max_depth=3, random_state=42), X, y)

    # 13. Decision Tree Deep
    save_sklearn_agent("team_ML_13_DT_Deep", "DecisionTree (depth=15)",
        DecisionTreeClassifier(max_depth=15, random_state=42), X, y)

    # 14. Extra Trees
    save_sklearn_agent("team_ML_14_ExtraTrees", "ExtraTreesClassifier (100t)",
        ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1), X, y)

    # 15. AdaBoost (algorithm kwarg removed in sklearn 1.8)
    save_sklearn_agent("team_ML_15_AdaBoost", "AdaBoostClassifier (100)",
        AdaBoostClassifier(n_estimators=100, random_state=42), X, y)

    # 16. MLP Small
    save_sklearn_agent("team_ML_16_MLP_Small", "MLPClassifier (100->50)",
        MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=300,
                      random_state=42, early_stopping=True), X, y)

    # 17. MLP Large
    save_sklearn_agent("team_ML_17_MLP_Large", "MLPClassifier (200->100->50)",
        MLPClassifier(hidden_layer_sizes=(200, 100, 50), max_iter=500,
                      random_state=42, early_stopping=True), X, y)

    # 18. PyTorch Neural Net
    save_pytorch_agent("team_ML_18_PyTorch_NN", X, y)

    # 19. Late-game specialist (trained only on rounds_remaining < 150)
    save_sklearn_agent("team_ML_19_LateGame_XGB", "XGBoost (late-game subset only)",
        XGBClassifier(n_estimators=200, max_depth=6, random_state=42,
                      eval_metric='logloss', verbosity=0), X_late, y_late)

    # 20. Manual Majority-Vote Ensemble (XGB + LGB + RF)
    # VotingClassifier rejects XGBClassifier in sklearn 1.8 — use manual class instead
    class ManualEnsemble:
        def __init__(self):
            from xgboost import XGBClassifier as _XGB
            from lightgbm import LGBMClassifier as _LGB
            from sklearn.ensemble import RandomForestClassifier as _RF
            self.models = [
                _XGB(n_estimators=200, max_depth=6, random_state=42,
                     eval_metric='logloss', verbosity=0),
                _LGB(n_estimators=200, random_state=42, verbosity=-1),
                _RF(n_estimators=100, random_state=42, n_jobs=-1),
            ]

        def fit(self, X, y):
            for m in self.models:
                m.fit(X, y)
            return self

        def predict(self, X):
            preds = np.array([m.predict(X) for m in self.models])   # (3, n)
            return np.apply_along_axis(
                lambda row: np.bincount(row.astype(int)).argmax(), axis=0, arr=preds
            )

        def score(self, X, y):
            return (self.predict(X) == y).mean()

    save_sklearn_agent("team_ML_20_Ensemble", "ManualEnsemble (XGB+LGB+RF majority vote)",
        ManualEnsemble(), X, y)

    # ── Summary ───────────────────────────────────────────────────────────────
    created = [d for d in os.listdir(SUBS_DIR) if d.startswith("team_ML")]
    print(f"\n=== Training Complete ===")
    print(f"  ML agents created: {len(created)}/20")
    print(f"  Directory: {SUBS_DIR}")


if __name__ == "__main__":
    main()
