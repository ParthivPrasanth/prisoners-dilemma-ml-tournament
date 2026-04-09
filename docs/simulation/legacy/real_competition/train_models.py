"""
train_models.py
---------------
Trains 20 distinct ML models from the real tournament dataset.
Saves each model to real_competition/models/

Dataset: C:/Users/parth/Downloads/train (1).csv
Features used (7 numeric, tournament_phase excluded):
    aggression_score, cooperation_trend, volatility, noisy_reputation,
    opponent_energy, round, resource_percentile
Target: COOPERATE (1) / DEFECT (0)
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import xgboost as xgb
import lightgbm as lgb
import torch
import torch.nn as nn

# -- Paths -------------------------------------------------------------------
DATASET_PATH = r"C:\Users\parth\Downloads\train (1).csv"
MODELS_DIR   = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# -- Feature columns (exactly matching engine's compute_features output) ------
FEATURE_COLS = [
    "aggression_score",
    "cooperation_trend",
    "volatility",
    "noisy_reputation",
    "opponent_energy",
    "round",
    "resource_percentile",
]

# -- Load & prepare data ------------------------------------------------------
print("=" * 60)
print("Loading dataset...")
df = pd.read_csv(DATASET_PATH)
print(f"  Rows: {len(df):,}  |  Columns: {list(df.columns)}")

X = df[FEATURE_COLS].values.astype(np.float32)
y = (df["target"] == "COOPERATE").astype(int).values   # 1=COOPERATE, 0=DEFECT

coop_count  = int(y.sum())
defect_count = int((1 - y).sum())
print(f"  Class balance - COOPERATE: {coop_count:,} ({y.mean()*100:.1f}%)  "
      f"DEFECT: {defect_count:,} ({(1-y.mean())*100:.1f}%)")
print()

results = {}

# -- Helper -------------------------------------------------------------------
def train_and_save(name, model, X, y, use_pipeline=False):
    print(f"  Training {name}...", end=" ", flush=True)
    if use_pipeline:
        clf = Pipeline([("scaler", StandardScaler()), ("model", model)])
    else:
        clf = model
    clf.fit(X, y)
    preds = clf.predict(X)
    acc = accuracy_score(y, preds)
    path = os.path.join(MODELS_DIR, f"{name}.pkl")
    joblib.dump(clf, path)
    print(f"Train Acc: {acc*100:.2f}%  ->  saved {name}.pkl")
    results[name] = acc
    return clf


# ============================================================================
print("--- XGBoost (3 variants) ---")
train_and_save("xgb_shallow", xgb.XGBClassifier(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    eval_metric="logloss", verbosity=0), X, y)

train_and_save("xgb_deep", xgb.XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.05,
    eval_metric="logloss", verbosity=0), X, y)

train_and_save("xgb_fast", xgb.XGBClassifier(
    n_estimators=50, max_depth=4, learning_rate=0.3, subsample=0.8,
    eval_metric="logloss", verbosity=0), X, y)


# ============================================================================
print("\n--- LightGBM (3 variants) ---")
train_and_save("lgbm_default", lgb.LGBMClassifier(
    n_estimators=100, max_depth=-1, learning_rate=0.1,
    num_leaves=31, verbosity=-1), X, y)

train_and_save("lgbm_deep", lgb.LGBMClassifier(
    n_estimators=200, max_depth=8, learning_rate=0.05,
    num_leaves=63, verbosity=-1), X, y)

train_and_save("lgbm_fast", lgb.LGBMClassifier(
    n_estimators=50, max_depth=4, learning_rate=0.2,
    num_leaves=15, verbosity=-1), X, y)


# ============================================================================
print("\n--- Random Forest (3 variants) ---")
train_and_save("rf_shallow", RandomForestClassifier(
    n_estimators=100, max_depth=5, random_state=42), X, y)

train_and_save("rf_deep", RandomForestClassifier(
    n_estimators=200, max_depth=None, min_samples_leaf=2, random_state=42), X, y)

train_and_save("rf_fast", RandomForestClassifier(
    n_estimators=50, max_depth=8, max_features="sqrt", random_state=42), X, y)


# ============================================================================
print("\n--- Gradient Boosting (2 variants) ---")
train_and_save("gbm_standard", GradientBoostingClassifier(
    n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42), X, y)

train_and_save("gbm_conservative", GradientBoostingClassifier(
    n_estimators=200, max_depth=3, learning_rate=0.05,
    subsample=0.8, random_state=42), X, y)


# ============================================================================
print("\n--- Logistic Regression (2 variants) ---")
train_and_save("lr_l2", LogisticRegression(
    penalty="l2", C=1.0, max_iter=1000, random_state=42), X, y, use_pipeline=True)

train_and_save("lr_l1", LogisticRegression(
    penalty="l1", C=0.5, solver="liblinear", max_iter=1000, random_state=42),
    X, y, use_pipeline=True)


# ============================================================================
print("\n--- Decision Tree (2 variants) ---")
train_and_save("dt_shallow", DecisionTreeClassifier(
    max_depth=3, random_state=42), X, y)

train_and_save("dt_deep", DecisionTreeClassifier(
    max_depth=10, min_samples_leaf=5, random_state=42), X, y)


# ============================================================================
print("\n--- SVM (1 variant) ---")
train_and_save("svm_rbf", SVC(
    kernel="rbf", C=1.0, probability=True, random_state=42), X, y, use_pipeline=True)


# ============================================================================
print("\n--- KNN (1 variant) ---")
train_and_save("knn_k7", KNeighborsClassifier(
    n_neighbors=7, metric="euclidean"), X, y, use_pipeline=True)


# ============================================================================
print("\n--- Extra Trees (1 variant) ---")
train_and_save("extra_trees", ExtraTreesClassifier(
    n_estimators=100, max_depth=None, min_samples_leaf=2, random_state=42), X, y)


# ============================================================================
print("\n--- PyTorch MLP (1 variant) ---")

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

# Normalize features for MLP
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
y_tensor  = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

model_pt  = MLP(input_dim=7)
optimizer = torch.optim.Adam(model_pt.parameters(), lr=1e-3)
loss_fn   = nn.BCELoss()

print("  Training PyTorch MLP (20 epochs)...", end=" ", flush=True)
model_pt.train()
for epoch in range(20):
    optimizer.zero_grad()
    out  = model_pt(X_tensor)
    loss = loss_fn(out, y_tensor)
    loss.backward()
    optimizer.step()

model_pt.eval()
with torch.no_grad():
    preds_pt = (model_pt(X_tensor).squeeze() > 0.5).int().numpy()
acc_pt = accuracy_score(y, preds_pt)
print(f"Train Acc: {acc_pt*100:.2f}%")

pt_path     = os.path.join(MODELS_DIR, "mlp_torch.pt")
scaler_path = os.path.join(MODELS_DIR, "mlp_scaler.pkl")
torch.save(model_pt.state_dict(), pt_path)
joblib.dump(scaler, scaler_path)
print(f"  Saved mlp_torch.pt + mlp_scaler.pkl")
results["mlp_torch"] = acc_pt


# -- Summary ------------------------------------------------------------------
print("\n" + "=" * 60)
print("TRAINING COMPLETE - Summary")
print("=" * 60)
sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
for rank, (name, acc) in enumerate(sorted_results, 1):
    bar = "#" * int(acc * 30)
    print(f"  {rank:2}. {name:<22}  {acc*100:5.2f}%  {bar}")
print(f"\nAll {len(results)} models saved to: {os.path.abspath(MODELS_DIR)}")
