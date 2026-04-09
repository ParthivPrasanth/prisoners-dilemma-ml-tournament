import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.engine import TournamentEngine
from bots.strategies import BUILT_IN_BOTS

def main():
    print("--- PHASE 3: BOT BEHAVIOR VERIFICATION ---")
    
    # 200 rounds as planned
    engine = TournamentEngine(max_rounds=200)
    
    for name, bot_class in BUILT_IN_BOTS.items():
        engine.register_agent(
            agent_id=f"Bot_{name}",
            is_bot=True, 
            runner_func=bot_class().decide,
            strategy_type=name
        )
        
    engine.run_tournament()
    
    print("\n[PHASE 3 RESULTS]")
    for a in engine.state.agents.values():
        coops = a.action_history.count("COOPERATE")
        defects = a.action_history.count("DEFECT")
        ignores = a.action_history.count("IGNORE")
        total = max(1, len(a.action_history))

        c_rate = coops / total
        d_rate = defects / total
        i_rate = ignores / total
        print(f"Agent: {a.agent_id} | Strategy: {a.strategy_type} | C-Rate: {c_rate:.2f} | D-Rate: {d_rate:.2f} | I-Rate: {i_rate:.2f}")

        # HARD RULE: no bot should EVER produce IGNORE (removed from the game)
        assert i_rate == 0.0, f"{a.agent_id} produced IGNORE actions — IGNORE is not valid"

        # Soft behavioural checks use the CURRENT strategy_type (post-drift)
        # Drift can change an Aggressor to Cooperator mid-tournament, so we check
        # what the bot actually IS now, not what it started as.
        current = a.strategy_type

        if current == "Aggressor":
            assert d_rate > 0.5, f"Aggressor (post-drift) should still defect majority: {d_rate:.2f}"
        elif current == "Cooperator":
            assert c_rate > 0.5, f"Cooperator (post-drift) should still cooperate majority: {c_rate:.2f}"
        elif current == "Random":
            assert c_rate + d_rate == 1.0, "RandomBot should only produce COOPERATE or DEFECT"
        elif current == "GrimTrigger":
            # GrimTrigger cooperates until triggered — some C is expected early
            assert c_rate + d_rate == 1.0, "GrimTrigger should only produce COOPERATE or DEFECT"

    print("\nPhase 3: BOT BEHAVIOR VERIFICATION PASSED.")

if __name__ == "__main__":
    main()
