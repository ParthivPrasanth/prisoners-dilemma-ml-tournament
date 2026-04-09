import random
from typing import Dict, Any
from .base import Agent
from core.game import Action

class Aggressor(Agent):
    """Always defects."""
    def decide(self, state: Dict[str, Any]) -> str:
        return Action.DEFECT.value

class Cooperator(Agent):
    """Always cooperates."""
    def decide(self, state: Dict[str, Any]) -> str:
        return Action.COOPERATE.value

class RandomBot(Agent):
    """Returns a random action (COOPERATE or DEFECT), weighted 50/50."""
    def decide(self, state: Dict[str, Any]) -> str:
        return random.choice([Action.COOPERATE.value, Action.DEFECT.value])

class TitForTatBot(Agent):
    """
    Approximate Tit-for-Tat using the noisy feature vector.
    Uses recent cooperation_trend as the primary signal (more responsive than
    lifetime aggression), with lifetime aggression as a fallback.
    Fixed: reputation threshold was inverted (high reputation = cooperative).
    """
    def decide(self, state: Dict[str, Any]) -> str:
        cooperation_trend = state.get("cooperation_trend", 0.5)
        aggression = state.get("aggression_score", 0.0)
        reputation = state.get("noisy_reputation", 0.5)

        # Defect only if opponent is clearly aggressive — noise-tolerant thresholds
        if cooperation_trend < 0.4 or aggression > 0.5 or reputation < 0.4:
            return Action.DEFECT.value
        return Action.COOPERATE.value

class OpportunistBot(Agent):
    """
    Exploits passive cooperators while avoiding costly wars with aggressive opponents.
    Fixed: reputation threshold was too high (0.5), causing near-constant defection.
    Now only defects when opponent is clearly uncooperative (reputation < 0.3).
    """
    def decide(self, state: Dict[str, Any]) -> str:
        aggression = state.get("aggression_score", 0.0)
        opp_energy = state.get("opponent_energy", 100)
        reputation = state.get("noisy_reputation", 0.5)

        if aggression < 0.2:              # Opponent is a pushover — exploit them
            return Action.DEFECT.value
        if opp_energy < 80:               # Opponent is weak — kick them while down
            return Action.DEFECT.value
        if reputation < 0.3:              # Opponent is clearly uncooperative
            return Action.DEFECT.value
        return Action.COOPERATE.value     # Otherwise, cooperate to avoid retaliation

class TitForTwoTatsBot(Agent):
    """
    Tit-for-Two-Tats: A more forgiving, noise-resistant variant of TFT.
    Only retaliates after the opponent has been *persistently* aggressive —
    requiring both a low recent cooperation trend AND a high lifetime aggression
    score. A single noisy defection will NOT trigger retaliation.
    """
    def decide(self, state: Dict[str, Any]) -> str:
        cooperation_trend = state.get("cooperation_trend", 0.5)
        aggression = state.get("aggression_score", 0.0)

        # Both short-term AND long-term signals must agree before retaliating
        if cooperation_trend < 0.3 and aggression > 0.45:
            return Action.DEFECT.value
        return Action.COOPERATE.value

class SuspiciousTFTBot(Agent):
    """
    Suspicious Tit-for-Tat: starts by defecting for the first 10 rounds,
    then mirrors the opponent like standard TFT. Represents a cautious player
    who extends no trust until the opponent has demonstrated cooperative intent.
    Unlike naive TFT, it cannot be exploited in the opening rounds.
    """
    def decide(self, state: Dict[str, Any]) -> str:
        round_num = state.get("round", 0)
        cooperation_trend = state.get("cooperation_trend", 0.5)
        aggression = state.get("aggression_score", 0.0)

        # Opening phase: be suspicious until we have enough data
        if round_num < 10:
            return Action.DEFECT.value

        # After warm-up: mirror opponent like standard TFT
        if cooperation_trend < 0.4 or aggression > 0.5:
            return Action.DEFECT.value
        return Action.COOPERATE.value

class PavlovBot(Agent):
    """
    Win-Stay, Lose-Shift (Pavlov) approximation.
    Cooperates when the opponent has been cooperative recently (mutual coop = winning, stay).
    Defects when the opponent has been defecting recently (being exploited = losing, shift).
    Falls back to lifetime aggression_score for mixed signals.
    Recovers from noise-induced defection spirals faster than TFT.
    """
    def decide(self, state: Dict[str, Any]) -> str:
        cooperation_trend = state.get("cooperation_trend", 0.5)
        aggression = state.get("aggression_score", 0.5)

        if cooperation_trend > 0.6:      # recent cooperation → stay (cooperate)
            return Action.COOPERATE.value
        if cooperation_trend < 0.4:      # being exploited recently → shift (defect)
            return Action.DEFECT.value
        if aggression < 0.4:             # mixed signals: lifetime reputation is good
            return Action.COOPERATE.value
        return Action.DEFECT.value

class GenerousTFTBot(Agent):
    """
    Generous Tit-for-Tat: mirrors opponent behaviour but forgives with 10% probability
    even when TFT would normally defect. Prevents death spirals caused by feature noise
    — the canonical noise-resistant strategy from Axelrod's follow-up tournaments.
    """
    def decide(self, state: Dict[str, Any]) -> str:
        cooperation_trend = state.get("cooperation_trend", 0.5)
        aggression = state.get("aggression_score", 0.0)

        should_defect = cooperation_trend < 0.5 and aggression > 0.35
        if should_defect:
            if random.random() < 0.1:    # 10% chance to forgive and cooperate anyway
                return Action.COOPERATE.value
            return Action.DEFECT.value
        return Action.COOPERATE.value

class GrimTriggerBot(Agent):
    """
    Grim Trigger: cooperates unconditionally until the opponent crosses the defection
    threshold (aggression_score > 0.2), then defects for the rest of the tournament.
    Threshold of 0.2 is noise-safe: a pure cooperator reads at most ~0.12 after noise.
    High deterrence — very profitable against cooperators, unforgiving once triggered.
    """
    def decide(self, state: Dict[str, Any]) -> str:
        aggression = state.get("aggression_score", 0.0)
        if aggression > 0.2:             # triggered — defect permanently
            return Action.DEFECT.value
        return Action.COOPERATE.value

# Map of built-in strategies
BUILT_IN_BOTS = {
    "Aggressor":     Aggressor,
    "Cooperator":    Cooperator,
    "Random":        RandomBot,
    "TitForTat":     TitForTatBot,
    "Opportunist":   OpportunistBot,
    "TitForTwoTats": TitForTwoTatsBot,
    "SuspiciousTFT": SuspiciousTFTBot,
    "Pavlov":        PavlovBot,
    "GenerousTFT":   GenerousTFTBot,
    "GrimTrigger":   GrimTriggerBot,
}
