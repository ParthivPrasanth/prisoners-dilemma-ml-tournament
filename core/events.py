import random
from typing import List, Dict, Callable

from .state import TournamentState
from bots.strategies import BUILT_IN_BOTS

# Behavioral families for cross-family drift assignment.
# Drift always picks a strategy from a DIFFERENT family to guarantee
# a meaningful personality flip — purely for spectacle.
STRATEGY_FAMILIES = {
    "aggressive":  ["Aggressor", "GrimTrigger"],
    "cooperative": ["Cooperator", "GenerousTFT", "Pavlov"],
    "adaptive":    ["TitForTat", "TitForTwoTats", "SuspiciousTFT"],
    "mixed":       ["Random", "Opportunist"],
}

def _get_family(strategy_name: str) -> str:
    """Returns the family name for a given strategy."""
    for family, members in STRATEGY_FAMILIES.items():
        if strategy_name in members:
            return family
    return "mixed"  # fallback for any unknown strategy


def apply_drift_event(
    state: TournamentState,
    agent_runners: Dict[str, Callable],
    drift_percentage: float = 0.3,
) -> List[str]:
    """
    Randomly selects ~30% of built-in bots and dramatically flips their strategy
    to one from a completely different behavioral family.

    Spectacle improvements vs original:
    - Cross-family assignment: an Aggressor becomes Cooperative or Adaptive,
      never just a slightly different aggressive variant.
    - Neutral history reset (0.5): the drifted bot appears ambiguous to opponents,
      not suspiciously clean (which previously looked identical to a new cooperator).

    Returns list of affected agent IDs.
    """
    eligible_bots = [
        agent_id for agent_id, agent in state.agents.items() if agent.is_bot
    ]

    num_to_drift = max(1, int(len(eligible_bots) * drift_percentage))
    drift_targets = random.sample(eligible_bots, min(num_to_drift, len(eligible_bots)))

    available_strategies = list(BUILT_IN_BOTS.keys())

    for bot_id in drift_targets:
        agent_state = state.agents[bot_id]

        # Track pre-drift score
        agent_state.pre_drift_score = agent_state.resource_score
        agent_state.post_drift_score = agent_state.resource_score

        old_strategy = agent_state.strategy_type
        old_family = _get_family(old_strategy)

        # Cross-family assignment: pick from a different behavioral family
        cross_family_candidates = [
            s for s in available_strategies
            if s != old_strategy and _get_family(s) != old_family
        ]
        # Fallback: if somehow no cross-family candidate exists, allow same-family
        candidates = cross_family_candidates if cross_family_candidates else [
            s for s in available_strategies if s != old_strategy
        ]

        if candidates:
            new_strategy = random.choice(candidates)
            agent_state.strategy_type = new_strategy
            agent_runners[bot_id] = BUILT_IN_BOTS[new_strategy]().decide

        # Neutral history reset: appear ambiguous (0.5), not suspiciously cooperative (0.0)
        # Uses a synthetic 1/2 prior so reputation reads as unknown, not trustworthy
        agent_state.action_history = []
        agent_state._coop_count = 1
        agent_state._total_count = 2
        agent_state.reputation_score = 0.5

    return drift_targets
