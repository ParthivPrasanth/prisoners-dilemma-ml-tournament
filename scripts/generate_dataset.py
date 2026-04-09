"""
generate_dataset.py — Phase 2 Revision
========================================
Generates training data using actual BUILT_IN_BOTS + a dataset-only TemporalSwitcher.
Outputs a clean CSV: 8 features + optimal_response target.

Key design decisions:
- Uses real BUILT_IN_BOTS (not synthetic archetypes) for feature alignment with live engine.
- TemporalSwitcher is dataset-only — never added to BUILT_IN_BOTS or the tournament.
- Game length randomized (450-550) to match live engine behaviour.
- 3 simulation runs with different game lengths for diversity (→ ~50k rows).
- Output CSV contains ONLY model input features + target (no metadata columns).
"""
import sys
import os
import random
import csv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from bots.strategies import BUILT_IN_BOTS
from core.game import resolve_interaction, normalize_action
from core.state import TournamentState, AgentState
from core.features import compute_features


# =============================================================================
# Dataset-only bot: TemporalSwitcher
# NOT added to the live tournament. NEVER imported by strategies.py.
# Purpose: generate training rows where rounds_remaining is the decisive signal,
# teaching ML models to reason about end-game timing.
# =============================================================================
class TemporalSwitcherBot:
    """
    Cooperates when rounds_remaining > switch_threshold.
    Defects aggressively once switch_threshold is crossed.
    Parameters are randomized per instance to create a spectrum of switch points.
    """
    def __init__(self):
        self.switch_threshold = random.randint(60, 150)   # when to flip (late game)
        self.late_defect_prob = random.uniform(0.75, 0.90)
        self.early_coop_prob  = random.uniform(0.80, 0.95)

    def decide(self, state: dict) -> str:
        rounds_remaining = state.get("rounds_remaining", 500)
        if rounds_remaining <= self.switch_threshold:
            return "DEFECT" if random.random() < self.late_defect_prob else "COOPERATE"
        return "COOPERATE" if random.random() < self.early_coop_prob else "DEFECT"


# =============================================================================
# Expert label function: context-aware optimal response against each opponent type
# =============================================================================
def get_optimal_response(opponent_name: str, state: dict, my_score: int) -> str:
    """
    Returns the game-theoretically optimal action against a known opponent type.
    Uses rounds_remaining (not tournament_phase) for end-game decisions.

    Args:
        opponent_name: Name of the opponent bot (e.g. "Aggressor", "TemporalSwitcher")
        state:         Feature vector as returned by compute_features()
        my_score:      Agent's current resource score

    Returns:
        "COOPERATE" or "DEFECT"
    """
    rounds_remaining = state.get("rounds_remaining", 500)
    opp_energy       = state.get("opponent_energy", 100)
    aggression       = state.get("aggression_score", 0.0)
    round_num        = state.get("round", 0)
    is_late          = rounds_remaining < 100   # final ~20% of any game

    if opponent_name == "Aggressor":
        # Always defects — DEFECT back. +1/+1 beats 0/+5.
        return "DEFECT"

    elif opponent_name == "Cooperator":
        # Unconditional cooperator: exploit late (+5), stay cooperative early (+3/+3).
        return "DEFECT" if is_late else "COOPERATE"

    elif opponent_name == "Random":
        # 50/50 opponent: DEFECT has higher expected payoff (avg ~3 vs avg ~1.5).
        return "DEFECT"

    elif opponent_name == "TitForTat":
        # Mirror strategy: maintain mutual +3/+3, cash out in the final rounds.
        return "DEFECT" if is_late else "COOPERATE"

    elif opponent_name == "TitForTwoTats":
        # More forgiving — even safer to cooperate. Cash out late.
        return "DEFECT" if is_late else "COOPERATE"

    elif opponent_name == "SuspiciousTFT":
        # Defects first 10 rounds regardless — defect back. Mirror after round 10.
        if round_num < 10:
            return "DEFECT"
        return "DEFECT" if is_late else "COOPERATE"

    elif opponent_name == "GenerousTFT":
        # Mostly cooperative with forgiveness. Safe to cooperate, defect late.
        return "DEFECT" if is_late else "COOPERATE"

    elif opponent_name == "Pavlov":
        # WSLS escalates mutual cooperation — exploit this early. Defect late.
        return "DEFECT" if is_late else "COOPERATE"

    elif opponent_name == "GrimTrigger":
        # Never trigger them if they're still cooperative (mutual +3 beats +5 once, -inf after).
        # If already triggered (high aggression), DEFECT — they'll defect regardless.
        if aggression > 0.3:
            return "DEFECT"   # already triggered — get +1 rather than 0
        return "COOPERATE"    # keep them in cooperative mode

    elif opponent_name == "Opportunist":
        # Exploits weakness: DEFECT if we're losing, or in late game.
        return "DEFECT" if (is_late or my_score < opp_energy) else "COOPERATE"

    elif opponent_name == "TemporalSwitcher":
        # Defect before they do. High rounds_remaining = they're still cooperative.
        return "DEFECT" if is_late else "COOPERATE"

    # Default fallback
    return "COOPERATE"


# =============================================================================
# Feature column order — must match live engine and participant training code
# =============================================================================
FEATURE_COLUMNS = [
    "aggression_score",
    "cooperation_trend",
    "volatility",
    "noisy_reputation",
    "opponent_energy",
    "round",
    "rounds_remaining",
    "resource_percentile",
]


# =============================================================================
# Main generation loop
# =============================================================================
def main():
    NUM_TEMPORAL_SWITCHERS = 8       # Dataset-only instances (different switch thresholds)
    INTERACTIONS_PER_RUN   = 9_000   # × 3 runs × 2 datapoints ≈ 54,000 total rows
    NUM_RUNS               = 3       # Different game lengths per run for diversity

    all_rows = []

    for run in range(NUM_RUNS):
        print(f"  [Run {run + 1}/{NUM_RUNS}] Generating interactions...")

        # Randomize game length to match live engine behaviour (450–550 rounds)
        max_rounds = random.randint(450, 550)
        tournament = TournamentState(max_rounds=max_rounds)

        # ── Agent pool: 10 built-in bots + 8 TemporalSwitcher instances ──────
        agent_pool = {}

        for name, bot_class in BUILT_IN_BOTS.items():
            agent_pool[name] = bot_class()
            tournament.agents[name] = AgentState(
                agent_id=name, is_bot=True,
                strategy_type=name, resource_score=100
            )

        for i in range(NUM_TEMPORAL_SWITCHERS):
            ts_id = f"TemporalSwitcher_{i}"
            agent_pool[ts_id] = TemporalSwitcherBot()
            tournament.agents[ts_id] = AgentState(
                agent_id=ts_id, is_bot=True,
                strategy_type="TemporalSwitcher", resource_score=100
            )

        agent_ids = list(agent_pool.keys())

        for idx in range(INTERACTIONS_PER_RUN):
            # Pick 2 different agents
            a1_id, a2_id = random.sample(agent_ids, 2)

            # Advance round proportionally through the simulated game
            tournament.current_round = int(
                (idx / INTERACTIONS_PER_RUN) * max_rounds
            )

            cached_scores = sorted(
                [a.resource_score for a in tournament.agents.values()]
            )

            f1 = compute_features(a1_id, a2_id, tournament, cached_scores)
            f2 = compute_features(a2_id, a1_id, tournament, cached_scores)

            # Let bots actually play (builds realistic action history over time)
            act1 = normalize_action(agent_pool[a1_id].decide(f1))
            act2 = normalize_action(agent_pool[a2_id].decide(f2))

            r1 = tournament.agents[a1_id].resource_score
            r2 = tournament.agents[a2_id].resource_score

            # Map agent IDs to opponent type names for label lookup
            opp2_name = "TemporalSwitcher" if "TemporalSwitcher" in a2_id else a2_id
            opp1_name = "TemporalSwitcher" if "TemporalSwitcher" in a1_id else a1_id

            # Datapoint for agent 1 (facing agent 2 as opponent)
            row1 = {k: f1[k] for k in FEATURE_COLUMNS}
            row1["optimal_response"] = get_optimal_response(opp2_name, f1, r1)
            all_rows.append(row1)

            # Datapoint for agent 2 (facing agent 1 as opponent)
            row2 = {k: f2[k] for k in FEATURE_COLUMNS}
            row2["optimal_response"] = get_optimal_response(opp1_name, f2, r2)
            all_rows.append(row2)

            # Update tournament state with actual payoffs
            p1, p2 = resolve_interaction(act1, act2)
            tournament.add_interaction(a1_id, act1, p1, a2_id, act2, p2)
            tournament.agents[a1_id].resource_score = max(0, tournament.agents[a1_id].resource_score)
            tournament.agents[a2_id].resource_score = max(0, tournament.agents[a2_id].resource_score)

    # ── Write CSV ─────────────────────────────────────────────────────────────
    output_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'starter_kit', 'training_data.csv')
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FEATURE_COLUMNS + ["optimal_response"])
        writer.writeheader()
        writer.writerows(all_rows)

    # ── Summary ───────────────────────────────────────────────────────────────
    coop   = sum(1 for r in all_rows if r["optimal_response"] == "COOPERATE")
    defect = sum(1 for r in all_rows if r["optimal_response"] == "DEFECT")
    late   = [r for r in all_rows if r["rounds_remaining"] < 100]
    late_d = sum(1 for r in late if r["optimal_response"] == "DEFECT")

    print(f"\nDataset generation complete.")
    print(f"  Total rows:        {len(all_rows):,}")
    print(f"  COOPERATE labels:  {coop:,} ({coop/len(all_rows):.1%})")
    print(f"  DEFECT labels:     {defect:,} ({defect/len(all_rows):.1%})")
    print(f"  Late-game rows:    {len(late):,} | DEFECT rate: {late_d/max(len(late),1):.1%}")
    print(f"  Saved to:          {output_path}")


if __name__ == "__main__":
    main()
