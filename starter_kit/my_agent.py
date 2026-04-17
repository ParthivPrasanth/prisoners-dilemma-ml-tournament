"""
my_agent.py — Your Agent Entry Point
======================================
This is the file you submit to the tournament. The engine imports it and calls
your decide() function once every round.

Please read `participant_guide.md` for the full rules, payoff matrix, and
feature descriptions.
"""

import numpy as np  # Remove if not needed

# =============================================================================
# SECTION 1: GLOBAL VARIABLES
# =============================================================================
# If you are using a machine learning model, declare it here as a global
# variable so it can be loaded once in initialize() and reused every round
# without paying the disk I/O cost repeatedly.

model = None   # Replace with your model type if needed


# =============================================================================
# SECTION 2: INITIALIZATION HOOK (Optional — critical for ML agents)
# =============================================================================
# The engine calls initialize() exactly ONCE before the first round.
# This is the correct place to load models, read config files, or build lookup tables.
#
# If you don't have a model to load, you can delete this function entirely.

def initialize():
    """
    Called once at tournament startup. Load models or data here.
    The 50-round grace period means cold-start delays here won't cost you strikes.
    """
    global model

    # ── Example: Load a scikit-learn model ──────────────────────────────────
    # import pickle
    # with open("model.pkl", "rb") as f:
    #     model = pickle.load(f)

    # ── Example: Load a PyTorch model ───────────────────────────────────────
    # import torch
    # model = torch.load("model.pt", map_location="cpu")
    # model.eval()

    # ── Example: Load an XGBoost model ──────────────────────────────────────
    # import xgboost as xgb
    # model = xgb.XGBClassifier()
    # model.load_model("model.json")

    pass  # Remove this once your load code is in place


# =============================================================================
# SECTION 3: THE DECISION FUNCTION (Required)
# =============================================================================

def decide(state: dict) -> str:
    """
    Called every round. The engine passes in the current game state as a
    dictionary. You must return "COOPERATE" or "DEFECT".

    See participant_guide.md for the full 8-feature state schema.

    DEFENSIVE CODING: Always use .get(key, default) — never state["key"].
    During the warmup round (round=-1), some keys may be absent. A crash
    counts as a strike.

    Args:
        state:  Dictionary of the 8 game features.

    Returns:
        "COOPERATE" or "DEFECT"
    """

    # ── Extract features (with safe defaults) ─────────────────────────────
    # aggression_score: use 0.5 (neutral) as fallback
    # cooperation_trend: use 0.5 (neutral) as fallback
    # rounds_remaining: use 500 (assume game just started) as fallback
    # resource_percentile: use 0.5 (middle of the pack) as fallback

    aggression  = state.get("aggression_score",    0.5)
    trend       = state.get("cooperation_trend",   0.5)
    reputation  = state.get("noisy_reputation",    0.5)
    rounds_left = state.get("rounds_remaining",    500)
    percentile  = state.get("resource_percentile", 0.5)

    # =========================================================================
    # STRATEGY SECTION — Edit everything below this line.
    # =========================================================================

    # ── Strategy A: ML model ─────────────────────────────────────────────────
    # Uncomment this block and delete Strategy B if you are using a trained model.
    # The feature order below matches the columns in training_data.csv exactly.
    #
    # if model is not None:
    #     features = [
    #         state.get("aggression_score",    0.5),
    #         state.get("cooperation_trend",   0.5),
    #         state.get("volatility",          0.5),
    #         state.get("noisy_reputation",    0.5),
    #         state.get("opponent_energy",     100),
    #         state.get("round",               0),
    #         state.get("rounds_remaining",    500),
    #         state.get("resource_percentile", 0.5),
    #     ]
    #     prediction = model.predict([features])[0]
    #     return "COOPERATE" if prediction == 1 else "DEFECT"

    # ── Strategy B: Heuristic (default — replace or extend as you see fit) ──
    #
    # This is a very simple baseline strategy. It cooperates by default,
    # but defects if the opponent has recently been aggressive.
    
    if trend < 0.5:
        return "DEFECT"
        
    return "COOPERATE"
