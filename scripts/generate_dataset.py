import sys
import os
import random
import json
from dataclasses import dataclass, field
from typing import Dict, Any, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.game import Action, resolve_interaction
from core.state import TournamentState, AgentState
from core.features import compute_features

class ParameterizedAgent:
    def __init__(self, agent_id: str, archetype: str):
        self.agent_id = agent_id
        self.archetype = archetype
        self.params = {}
        self.state = {}
        
        # 1. Aggressor
        if archetype == "Aggressor":
            self.params["aggression_threshold"] = random.uniform(50, 95)
            self.params["pressure_defect_prob"] = random.uniform(0.85, 0.9)
            self.params["coop_bias"] = random.uniform(0.1, 0.25)
            self.params["epsilon"] = random.uniform(0.02, 0.09)
            
        # 2. Noisy Tit-For-Tat
        elif archetype == "NoisyTFT":
            self.params["forgiveness_rate"] = random.uniform(0.1, 0.3)
            self.params["memory_window"] = random.choice([1, 2, 3, 4])
            self.params["epsilon"] = random.uniform(0.03, 0.10)
            
        # 3. Opportunist
        elif archetype == "Opportunist":
            self.params["advantage_threshold"] = random.uniform(5, 35)
            self.params["risk_appetite"] = random.uniform(0.7, 0.8)
            self.params["epsilon"] = random.uniform(0.05, 0.12)
            
        # 4. Defensive Stabilizer
        elif archetype == "DefensiveStabilizer":
            self.params["volatility_tolerance"] = random.uniform(0.15, 0.5)
            self.params["volatility_defect_prob"] = random.uniform(0.6, 0.8)
            self.params["cooperation_bias"] = random.uniform(0.65, 0.9)
            self.params["panic_threshold"] = random.uniform(30, 75)
            self.params["epsilon"] = random.uniform(0.02, 0.08)
            
        # 5. Adaptive Shifter
        elif archetype == "AdaptiveShifter":
            self.params["switch_round"] = random.uniform(100, 400)
            self.params["switch_condition_threshold"] = random.uniform(30, 85)
            self.params["initial_mode"] = random.choice(["cooperative", "aggressive"])
            self.params["aggressive_defect_prob"] = random.uniform(0.8, 0.9)
            self.params["epsilon"] = random.uniform(0.04, 0.12)
            
            self.state["mode"] = self.params["initial_mode"]
            self.state["switched"] = False

    def decide(self, state: Dict[str, Any], history: List[tuple], my_resources: int) -> str:
         opponent_last_action = history[-1][1] if history else None
         
         # Global randomness
         if random.random() < self.params["epsilon"]:
             return random.choice([Action.COOPERATE.value, Action.DEFECT.value])
             
         # 1. AGGRESSOR
         if self.archetype == "Aggressor":
             if state.get("opponent_energy", 100) < self.params["aggression_threshold"]:
                 return Action.DEFECT.value if random.random() < self.params["pressure_defect_prob"] else Action.COOPERATE.value
             if opponent_last_action == Action.DEFECT.value:
                 return Action.DEFECT.value
             return Action.COOPERATE.value if random.random() < self.params["coop_bias"] else Action.DEFECT.value
             
         # 2. NOISY TFT
         elif self.archetype == "NoisyTFT":
             if not history:
                 return Action.COOPERATE.value
                 
             window = self.params["memory_window"]
             recent_opp_actions = [h[1] for h in history[-window:]]
             defections = sum(1 for a in recent_opp_actions if a == Action.DEFECT.value)
             
             if defections > 0:
                 if random.random() < self.params["forgiveness_rate"]:
                     return Action.COOPERATE.value
                 return Action.DEFECT.value
             return Action.COOPERATE.value
             
         # 3. OPPORTUNIST
         elif self.archetype == "Opportunist":
             opp_resources = state.get("opponent_energy", 100)
             if my_resources > opp_resources + self.params["advantage_threshold"]:
                 if random.random() < self.params["risk_appetite"]:
                     return Action.DEFECT.value
             
             if state.get("aggression_score", 0.0) > 0.5:
                 return Action.DEFECT.value
             if state.get("cooperation_trend", 0.0) > 0.6:
                 return Action.COOPERATE.value if random.random() < 0.85 else Action.DEFECT.value
                 
             return Action.COOPERATE.value if random.random() < 0.6 else Action.DEFECT.value
             
         # 4. DEFENSIVE STABILIZER
         elif self.archetype == "DefensiveStabilizer":
             if state.get("volatility", 0.0) > self.params["volatility_tolerance"]:
                 if random.random() < self.params["volatility_defect_prob"]:
                     return Action.DEFECT.value
             if my_resources < self.params["panic_threshold"]:
                 return Action.DEFECT.value
             if state.get("cooperation_trend", 0.0) > 0.5:
                 return Action.COOPERATE.value
                 
             return Action.COOPERATE.value if random.random() < self.params["cooperation_bias"] else Action.DEFECT.value
             
         # 5. ADAPTIVE SHIFTER
         elif self.archetype == "AdaptiveShifter":
             if not self.state["switched"]:
                 current_round = state.get("round", 0)
                 if current_round > self.params["switch_round"] and my_resources < self.params["switch_condition_threshold"]:
                     self.state["mode"] = "aggressive" if self.state["mode"] == "cooperative" else "cooperative"
                     self.state["switched"] = True
                     
             if self.state["mode"] == "cooperative":
                 if opponent_last_action == Action.DEFECT.value:
                     return Action.DEFECT.value
                 return Action.COOPERATE.value if random.random() < 0.95 else Action.DEFECT.value
             else: # aggressive mode
                 if state.get("cooperation_trend", 0.0) > 0.6:
                     return Action.DEFECT.value
                 return Action.DEFECT.value if random.random() < self.params["aggressive_defect_prob"] else Action.COOPERATE.value

         return Action.COOPERATE.value


def get_optimal_response(agent: ParameterizedAgent, state: Dict[str, Any], my_resources: int) -> str:
    """
    Returns a context-aware best long-term action against this archetype.
    """
    arch = agent.archetype
    opp_resources = state.get("opponent_energy", 100)
    tournament_phase = state.get("tournament_phase", "early")
    
    if arch == "Opportunist":
        if tournament_phase == "early":
            return Action.COOPERATE.value
        elif tournament_phase == "late" and my_resources > opp_resources:
            return Action.DEFECT.value
        return Action.COOPERATE.value
        
    elif arch == "AdaptiveShifter":
        if agent.state["mode"] == "cooperative":
            return Action.COOPERATE.value
        else:
            return Action.DEFECT.value
            
    elif arch == "Aggressor":
        # Defect heavily as they will exploit weakness and hold grudges
        if my_resources < agent.params.get("aggression_threshold", 80):
            return Action.DEFECT.value
        return Action.DEFECT.value
        
    elif arch == "NoisyTFT":
        # Always best to cooperate if possible, unless late game squeeze
        if tournament_phase == "late":
            return Action.DEFECT.value
        return Action.COOPERATE.value
        
    elif arch == "DefensiveStabilizer":
        # Highly cooperative if stable, C maintains their cooperation bias without volatility triggers
        if tournament_phase == "late" and my_resources > opp_resources:
            return Action.DEFECT.value
        return Action.COOPERATE.value

    return Action.DEFECT.value


def main():
    num_agents_per_archetype = 8
    archetypes = ["Aggressor", "NoisyTFT", "Opportunist", "DefensiveStabilizer", "AdaptiveShifter"]
    
    agents = {}
    tournament = TournamentState(max_rounds=500)
    
    # Init Agents
    for arch in archetypes:
        for i in range(num_agents_per_archetype):
            agent_id = f"{arch}_{i}"
            agents[agent_id] = ParameterizedAgent(agent_id, arch)
            tournament.agents[agent_id] = AgentState(
                agent_id=agent_id,
                is_bot=True,
                strategy_type=arch,
                resource_score=100
            )
            
    dataset = []
    agent_ids = list(agents.keys())
    total_interactions = 20000
    
    for interaction_idx in range(total_interactions):
        # Pick 2 random agents
        a1_id, a2_id = random.sample(agent_ids, 2)
        
        # Calculate proper tournament global round
        tournament.current_round = int((interaction_idx / total_interactions) * tournament.max_rounds)
        history = tournament.get_pairwise_history(a1_id, a2_id)
        
        cached_scores = sorted([a.resource_score for a in tournament.agents.values()])
        
        # F1/F2 computed with noise per standard pipeline
        f1 = compute_features(a1_id, a2_id, tournament, cached_scores)
        f2 = compute_features(a2_id, a1_id, tournament, cached_scores)
        
        agent1 = agents[a1_id]
        agent2 = agents[a2_id]
        
        h1 = history
        h2 = [(x[1], x[0]) for x in history]
        
        r1 = tournament.agents[a1_id].resource_score
        r2 = tournament.agents[a2_id].resource_score
        
        act1 = agent1.decide(f1, h1, r1)
        act2 = agent2.decide(f2, h2, r2)
        
        # Store datapoints with context-aware optimal responses
        dataset.append({
            "features": f1,
            "opponent_type": agent2.archetype,
            "opponent_next_action": act2,
            "optimal_response": get_optimal_response(agent2, f1, r1)
        })
        
        dataset.append({
            "features": f2,
            "opponent_type": agent1.archetype,
            "opponent_next_action": act1,
            "optimal_response": get_optimal_response(agent1, f2, r2)
        })
        
        p1, p2 = resolve_interaction(act1, act2)
        tournament.add_interaction(a1_id, act1, p1, a2_id, act2, p2)
        
        if tournament.agents[a1_id].resource_score < 0:
            tournament.agents[a1_id].resource_score = 0
        if tournament.agents[a2_id].resource_score < 0:
            tournament.agents[a2_id].resource_score = 0

    output_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'starter_kit', 'training_data.json'))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(dataset, f)
        
    print(f"Dataset Phase: Generation Complete")
    print(f"Produced {len(dataset)} records. Saved to {output_path}")

if __name__ == "__main__":
    main()
