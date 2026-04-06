"""
Trust Fall — Starter Agent Template
====================================
This is your entry point. The engine will call decide(state) every round.

RULES:
  - You MUST return one of: "COOPERATE", "DEFECT", or "IGNORE"
  - You receive a 'state' dictionary with current-round information
  - Do NOT rely on memory between calls — each call is independent
  - Keep execution fast (under 7 seconds per call)

OPTIONAL:
  - Define an initialize() function to load models or data once at startup.
    This avoids reloading heavy files every round.
"""


# ──────────────────────────────────────────────
# Optional: One-time initialization hook
# ──────────────────────────────────────────────
# Uncomment and use this if you have a model to load.
# The engine calls initialize() exactly once before any rounds begin.
#
# model = None
#
# def initialize():
#     global model
#     import pickle
#     with open("my_model.pkl", "rb") as f:
#         model = pickle.load(f)


# ──────────────────────────────────────────────
# Required: Decision function
# ──────────────────────────────────────────────
def decide(state: dict) -> str:
    """
    Called every round by the tournament engine.

    Args:
        state: A dictionary containing current-round information.
            Available keys may include:
                - round (int):             Current round number
                - max_rounds (int):        Total rounds in the tournament
                - opponent_energy (float): Opponent's current resource score
                - my_energy (float):       Your current resource score
                - noisy_reputation (float): Opponent's estimated cooperation rate (noisy)
                - aggression_score (float): Opponent's estimated aggression (noisy)

    Returns:
        One of: "COOPERATE", "DEFECT", or "IGNORE"
    """

    # ── Example: Simple threshold strategy ──
    # Cooperate if the opponent seems cooperative, otherwise defect.
    reputation = state.get("noisy_reputation", 0.5)

    if reputation > 0.5:
        return "COOPERATE"
    else:
        return "DEFECT"
