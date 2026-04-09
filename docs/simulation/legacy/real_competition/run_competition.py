"""
run_competition.py
------------------
Runs the real competition tournament.
  - 20 participant ML agents (from real_competition/agents/)
  - 6 built-in bots (Aggressor, Cooperator, Random, TitForTat, Opportunist, HiddenStressTest)
  - 500 rounds, timeout=10s (generous for PyTorch warmup), grace=50

Run from the project root:
    python real_competition/run_competition.py

Results exported to real_competition/results/
"""

import os
import sys
import time
import json
import random

# Make sure project root is on path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from core.engine import TournamentEngine
from bots.strategies import BUILT_IN_BOTS
from sandbox.loader import load_agent_filepaths
from sandbox.runner import PersistentAgentRunner
from server.app import start_server_thread, emit_leaderboard, emit_event
from utils.logger import TournamentLogger

# ── Config ────────────────────────────────────────────────────────────────────
ROUNDS           = 500
TIMEOUT          = 10.0    # Extra grace for PyTorch model load
GRACE_PERIOD     = 50
MAX_STRIKES      = 5
MAX_MEMORY_MB    = 512
RESET_INTERVAL   = 50
AGENTS_DIR       = os.path.join(os.path.dirname(__file__), "agents")
RESULTS_DIR      = os.path.join(os.path.dirname(__file__), "results")
LEADERBOARD_INTERVAL = 10

os.makedirs(RESULTS_DIR, exist_ok=True)
random.seed(42)   # Deterministic shuffle for reproducibility

# ── Result collectors ──────────────────────────────────────────────────────────
leaderboard_snapshots = []   # (round, leaderboard_list) for report
event_log = []


def main():
    logger = TournamentLogger()

    def handle_round_end(state):
        is_final    = (state.current_round == state.max_rounds)
        is_interval = (state.current_round % LEADERBOARD_INTERVAL == 0)
        if is_final or is_interval:
            agents = sorted(
                state.agents.values(), key=lambda a: a.resource_score, reverse=True
            )
            data = [
                {
                    "rank":          rank,
                    "agent_id":      a.agent_id,
                    "strategy_type": a.strategy_type,
                    "score":         a.resource_score,
                    "elo":           round(a.elo_rating, 1),
                    "is_bot":        a.is_bot,
                    "reputation":    round(a.reputation_score, 3),
                }
                for rank, a in enumerate(agents, 1)
            ]
            emit_leaderboard(data)
            leaderboard_snapshots.append((state.current_round, data))
            if is_final:
                print("  [Frontend] Final leaderboard pushed.")
                time.sleep(0.05)

    def handle_event(msg):
        emit_event(msg)
        event_log.append(msg)
        print(f"[EVENT] {msg}")

    # ── Start web server ───────────────────────────────────────────────────────
    print("Starting Flask web server on port 5000...")
    start_server_thread(port=5000)
    time.sleep(1)

    # ── Build engine ───────────────────────────────────────────────────────────
    engine = TournamentEngine(
        max_rounds=ROUNDS,
        on_round_end=handle_round_end,
        on_event=handle_event,
    )

    # Register built-in bots
    for name, bot_class in BUILT_IN_BOTS.items():
        engine.register_agent(
            agent_id=f"Bot_{name}",
            is_bot=True,
            runner_func=bot_class().decide,
            strategy_type=name,
        )
    print(f"Registered {len(BUILT_IN_BOTS)} built-in bots.")

    # Register participant ML agents
    custom_agents  = load_agent_filepaths(AGENTS_DIR)
    persistent_runners = []
    agent_strike_counts = {}

    for team_id, team_dir in custom_agents.items():
        def make_runner(t_dir=team_dir, a_id=team_id):
            p_runner = PersistentAgentRunner(
                t_dir, a_id,
                timeout=TIMEOUT,
                max_memory_mb=MAX_MEMORY_MB,
                reset_interval=RESET_INTERVAL,
            )
            persistent_runners.append(p_runner)
            tracker = {"strikes": 0}
            agent_strike_counts[a_id] = tracker

            def runner(state):
                current_round = state.get("round", 0)
                is_warmup     = (current_round == -1)
                in_grace      = (current_round < GRACE_PERIOD)

                if tracker["strikes"] >= MAX_STRIKES:
                    return "COOPERATE"
                try:
                    return p_runner(state, raise_on_error=is_warmup)
                except TimeoutError:
                    if not is_warmup and not in_grace:
                        tracker["strikes"] += 1
                        if tracker["strikes"] == MAX_STRIKES:
                            print(f"  [Engine] {a_id}: 5 timeout strikes — perma-banned!")
                    return "COOPERATE"
                except Exception as e:
                    if is_warmup:
                        raise
                    return "COOPERATE"

            return runner

        engine.register_agent(
            agent_id=team_id,
            is_bot=False,
            runner_func=make_runner(),
            strategy_type="Participant-ML",
        )

    print(f"Registered {len(custom_agents)} participant ML agents.")
    print(f"Total competitors: {len(engine.state.agents)}")

    # ── Warmup ─────────────────────────────────────────────────────────────────
    emit_leaderboard([])
    warmup_failures = engine.warmup_agents()
    excluded = {}
    for agent_id, reason in warmup_failures.items():
        agent_state = engine.state.agents.get(agent_id)
        if agent_state and not agent_state.is_bot:
            excluded[agent_id] = reason

    if excluded:
        print("  [Engine] Warmup failures (excluded):")
        for agent_id, reason in excluded.items():
            engine.agent_runners.pop(agent_id, None)
            engine.state.agents.pop(agent_id, None)
            msg = f"Excluded {agent_id}: {reason}"
            print(f"    - {msg}")
            emit_event(msg)
    else:
        emit_event("All agents passed warmup successfully!")

    # ── Run tournament ─────────────────────────────────────────────────────────
    t_start = time.time()
    emit_event(f"Tournament started! {len(engine.state.agents)} agents, {ROUNDS} rounds.")
    engine.run_tournament(skip_warmup=True)
    t_elapsed = time.time() - t_start

    emit_event("Tournament complete!")
    logger.export_leaderboard(engine.state)
    logger.export_summary(engine.state)

    # ── Export results for report ──────────────────────────────────────────────
    final_agents = sorted(
        engine.state.agents.values(),
        key=lambda a: a.resource_score,
        reverse=True,
    )

    # Build final leaderboard dict
    final_leaderboard = [
        {
            "rank":          rank,
            "agent_id":      a.agent_id,
            "strategy_type": a.strategy_type,
            "score":         a.resource_score,
            "elo":           round(a.elo_rating, 1),
            "is_bot":        a.is_bot,
            "reputation":    round(a.reputation_score, 3),
            "total_actions": len(a.action_history),
            "cooperate_pct": round(
                a.action_history.count("COOPERATE") / max(len(a.action_history), 1) * 100, 1
            ),
            "defect_pct":    round(
                a.action_history.count("DEFECT") / max(len(a.action_history), 1) * 100, 1
            ),
            "strikes":       agent_strike_counts.get(a.agent_id, {}).get("strikes", 0),
        }
        for rank, a in enumerate(final_agents, 1)
    ]

    results_data = {
        "meta": {
            "rounds":             ROUNDS,
            "total_agents":       len(engine.state.agents),
            "participant_agents": len(custom_agents),
            "builtin_bots":       len(BUILT_IN_BOTS),
            "excluded_agents":    list(excluded.keys()),
            "warmup_failures":    excluded,
            "elapsed_seconds":    round(t_elapsed, 1),
        },
        "final_leaderboard": final_leaderboard,
        "event_log":         event_log,
        "leaderboard_snapshots": leaderboard_snapshots,
    }

    out_path = os.path.join(RESULTS_DIR, "competition_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2)
    print(f"\nResults saved to: {out_path}")

    # ── Print quick summary ────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print(f"  TOURNAMENT COMPLETE — {len(engine.state.agents)} agents, {ROUNDS} rounds")
    print(f"  Elapsed: {t_elapsed:.1f}s")
    print("=" * 65)
    print(f"  {'Rank':<5} {'Agent':<38} {'Score':>7} {'Elo':>7} {'C%':>5}")
    print(f"  {'-'*5} {'-'*38} {'-'*7} {'-'*7} {'-'*5}")
    for entry in final_leaderboard:
        tag = " [BOT]" if entry["is_bot"] else ""
        print(
            f"  {entry['rank']:<5} {entry['agent_id'][:38]:<38} "
            f"{entry['score']:>7} {entry['elo']:>7.1f} "
            f"{entry['cooperate_pct']:>4.1f}%{tag}"
        )

    # Cleanup
    for p in persistent_runners:
        p.close()

    print("\nEngine shutdown complete.")
    time.sleep(2.0)


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
