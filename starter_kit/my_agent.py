"""
my_agent.py — Starter Agent Template
======================================
This is your entry point. The engine calls decide(state) every round.

RULES:
  - You MUST return one of: "COOPERATE" or "DEFECT"
  - Do NOT use "IGNORE" — it is not a valid action
  - Do NOT rely on memory between calls — each call is independent
  - Keep execution fast (under 5 seconds per call)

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
        state: A dictionary with the following keys:

            Feature            Type    Noisy?  Description
            ─────────────────────────────────────────────────────────────────
            aggression_score   float   yes     Opponent lifetime defect rate [0–1]
            cooperation_trend  float   yes     Opponent's last-10-round coop rate [0–1]
            volatility         float   yes     How often opponent switches action [0–1]
            noisy_reputation   float   yes     Opponent lifetime cooperation rate [0–1]
            opponent_energy    int     no      Opponent's current resource score
            round              int     no      Current round number
            rounds_remaining   int     no      Rounds left in this tournament
            resource_percentile float  yes     Your rank percentile in the field [0–1]

            "Noisy" features have Gaussian noise (σ=0.12) added — they are estimates,
            not exact values. Use them as signals, not ground truth.

    Returns:
        "COOPERATE" or "DEFECT"
    """

    # ── Example strategy: use rounds_remaining for end-game reasoning ──
    rounds_remaining = state.get("rounds_remaining", 500)
    aggression       = state.get("aggression_score", 0.5)
    reputation       = state.get("noisy_reputation", 0.5)

    # Late game: stop cooperating and secure your score
    if rounds_remaining < 50:
        return "DEFECT"

    # Early/mid game: cooperate with nice opponents, defect against aggressive ones
    if aggression > 0.6 or reputation < 0.3:
        return "DEFECT"

    return "COOPERATE"
