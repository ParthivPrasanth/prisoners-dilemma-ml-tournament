import time
import os
import random
import argparse
import json
from core.engine import TournamentEngine
from bots.strategies import BUILT_IN_BOTS
from sandbox.loader import load_agent_filepaths
from sandbox.runner import PersistentAgentRunner
from server.app import start_server_thread, emit_leaderboard, emit_event
from utils.logger import TournamentLogger

# FIX 4: Push leaderboard every N rounds, not only at 100%
_LEADERBOARD_UPDATE_INTERVAL = 10


def main():
    parser = argparse.ArgumentParser(description="Prisoner's Dilemma Tournament Engine")
    parser.add_argument("--rounds", type=int, default=500, help="Number of rounds")
    parser.add_argument("--agents-dir", type=str, default="submissions",
                        help="Directory for custom agents")
    parser.add_argument("--runs", type=int, default=1,
                        help="Number of multi-runs for averaging")
    parser.add_argument("--timeout", type=float, default=5.0,
                        help="Per-call agent timeout in seconds (default 5.0). "
                             "Increase if teams load large torch models from disk.")
    parser.add_argument("--grace-period", type=int, default=50,
                        help="Rounds before timeout strikes start counting (default 50). "
                             "Early-round variance shouldn't perma-ban agents.")
    parser.add_argument("--no-drift", action="store_true",
                        help="Disable the randomized mid-game strategy drift event.")
    args = parser.parse_args()

    # Randomize total rounds ±50 around the base (done BEFORE seeding so it's truly
    # random each run, not deterministic from seed 42). Prevents end-game timing exploits
    # where a bot knows exactly when the tournament will end.
    max_rounds = max(10, random.randint(args.rounds - 50, args.rounds + 50))
    print(f"  [Config] Tournament length: {max_rounds} rounds (base {args.rounds} \u00b150)")

    # SECTION 6: FAIRNESS — deterministic engine shuffle seed
    random.seed(42)

    logger = TournamentLogger()

    def handle_round_end(state):
        # FIX 4: Emit leaderboard every N rounds AND at the very end
        is_final = (state.current_round == state.max_rounds)
        is_interval = (state.current_round % _LEADERBOARD_UPDATE_INTERVAL == 0)
        if is_final or is_interval:
            agents = sorted(
                state.agents.values(), key=lambda a: a.resource_score, reverse=True
            )
            leaderboard_data = [
                {
                    "agent_id": a.agent_id,
                    "original_strategy": a.original_strategy,
                    "current_logic": a.strategy_type,
                    "score": a.resource_score,
                    "elo": a.elo_rating,
                }
                for a in agents
            ]
            if is_final:
                print("  [Frontend] Webpage Dashboard Updated (FINAL SCORES)!")
            emit_leaderboard(leaderboard_data)
            if is_final:
                time.sleep(0.05)  # Yield OS scheduling so Werkzeug drains the socket

    def handle_event(msg):
        emit_event(msg)
        logger.log_event("UPDATE", {"message": msg})
        print(f"[EVENT] {msg}")

    if not os.path.exists(args.agents_dir):
        os.makedirs(args.agents_dir)

    print("Starting Flask web server on port 5000...")
    start_server_thread(port=5000)
    time.sleep(1)

    aggregate_data = {} # agent_id -> {total_score, total_elo, count, identity, is_bot}

    for run in range(1, args.runs + 1):
        logger.set_run(run)
        print(f"\n--- TOURNAMENT RUN {run}/{args.runs} ---")

        # FIX 14: Only warmup on the first run — saves O(agents × subprocess) per run
        is_first_run = (run == 1)

        engine = TournamentEngine(
            max_rounds=max_rounds,
            on_round_end=handle_round_end,
            on_event=handle_event,
            no_drift=args.no_drift,
            logger=logger
        )

        for name, bot_class in BUILT_IN_BOTS.items():
            engine.register_agent(
                agent_id=f"Bot_{name}",
                is_bot=True,
                runner_func=bot_class().decide,
                strategy_type=name,
            )

        custom_agents = load_agent_filepaths(args.agents_dir)
        persistent_runners = []  # Keep track to close them later
        
        for team_id, team_dir in custom_agents.items():
            def make_sandbox_runner(t_dir=team_dir, a_id=team_id):
                # Ensure we instantiate a persistent runner only once per run
                p_runner = PersistentAgentRunner(t_dir, a_id, timeout=args.timeout, max_memory_mb=512, reset_interval=50)
                persistent_runners.append(p_runner)
                tracker = {"strikes": 0}

                def runner(state):
                    current_round = state.get("round", 0)
                    is_warmup = (current_round == -1)
                    in_grace = (current_round < args.grace_period)

                    if tracker["strikes"] >= 5:
                        return "COOPERATE"
                    try:
                        return p_runner(state, raise_on_error=is_warmup)
                    except TimeoutError:
                        if not is_warmup and not in_grace:
                            tracker["strikes"] += 1
                            if tracker["strikes"] == 5:
                                print(f"  [Engine] {a_id} HIT 5 TIMEOUT STRIKES! Perma-banned to COOPERATE.")
                        elif in_grace and not is_warmup:
                            print(f"  [Engine] {a_id} timed out in grace period (round {current_round}) — no strike counted.")
                        raise

                return runner

            engine.register_agent(
                agent_id=team_id,
                is_bot=False,
                runner_func=make_sandbox_runner(),
                strategy_type="Participant",
            )

        if is_first_run:
            warmup_failures = engine.warmup_agents()
            excluded = {}
            for agent_id, reason in warmup_failures.items():
                agent_state = engine.state.agents.get(agent_id)
                if agent_state and not agent_state.is_bot:
                    excluded[agent_id] = reason

            if excluded:
                print("  [Engine] Warmup failures (excluded from tournament):")
                emit_event("Warmup failures detected. Excluding broken participant agents.")
                for agent_id, reason in excluded.items():
                    engine.agent_runners.pop(agent_id, None)
                    engine.state.agents.pop(agent_id, None)
                    msg = f"Excluded {agent_id}: {reason}"
                    print(f"    - {msg}")
                    emit_event(msg)
            else:
                emit_event("Warmup completed with no participant exclusions.")

        # Forcibly clear any stale leaderboard data from un-refreshed browser tabs
        emit_leaderboard([])

        emit_event(f"Tournament Run {run} Started!")
        # Warmup already handled in main on first run; skip inside engine.
        engine.run_tournament(skip_warmup=True)

        emit_event(f"Tournament Run {run} Completed Successfully!")

        logger.export_leaderboard(engine.state)
        logger.export_summary(engine.state)

        for a_id, a in engine.state.agents.items():
            if a_id not in aggregate_data:
                aggregate_data[a_id] = {
                    "total_score": 0, "total_elo": 0, "count": 0,
                    "identity": a.original_strategy,
                    "is_bot": a.is_bot,
                    "scores": [],
                    "total_coops": 0,
                    "total_actions": 0
                }
            aggregate_data[a_id]["total_score"] += a.resource_score
            aggregate_data[a_id]["total_elo"] += a.elo_rating
            aggregate_data[a_id]["count"] += 1
            aggregate_data[a_id]["scores"].append(a.resource_score)
            aggregate_data[a_id]["total_coops"] += getattr(a, "_coop_count", 0)
            aggregate_data[a_id]["total_actions"] += getattr(a, "_total_count", 0)
            
        # Clean up processes for this run
        for p_runner in persistent_runners:
            p_runner.close()

    print("\n Tournament Complete!")
    
    # After All Runs: Compute and Emit Master Leaderboard
    if args.runs > 0:
        master_list = []
        for a_id, d in aggregate_data.items():
            avg_s = d["total_score"] / d["count"]
            avg_e = d["total_elo"] / d["count"]
            
            # Coop Rate Calculation
            coop_pct = (d["total_coops"] / d["total_actions"] * 100) if d["total_actions"] > 0 else 0
            
            # Stability Calculation: 100 - ((Swing / AvgScore) * 100)
            if len(d["scores"]) > 1:
                swing = max(d["scores"]) - min(d["scores"])
                stability = max(0, 100.0 - ((swing / max(avg_s, 1)) * 100.0))
            else:
                stability = 100.0
                
            master_list.append({
                "agent_id": a_id,
                "original_strategy": d["identity"],
                "score": avg_s,
                "elo": avg_e,
                "is_bot": d["is_bot"],
                "coop_pct": round(coop_pct, 1),
                "stability": round(stability, 1)
            })
        
        master_list.sort(key=lambda x: x["score"], reverse=True)
        
        # Save a Grand Master Summary
        master_summary = {
            "total_runs": args.runs,
            "timestamp": logger.timestamp,
            "rankings": master_list
        }
        with open(os.path.join(logger.log_dir, f"master_summary_{logger.timestamp}.json"), "w") as f:
            json.dump(master_summary, f, indent=2)

        emit_event("🏆 TOURNAMENT COMPLETE! Calculating Master Rankings...")
        from server.app import emit_master_results
        emit_master_results(master_list)
        time.sleep(0.5) # allow websocket to flush before shutting down UI logic
        
        print("\n=== MASTER LEADERBOARD (AVERAGED) ===")
        for i, entry in enumerate(master_list, 1):
            print(f"{i}. {entry['agent_id']} | Avg Score: {entry['score']:.1f} | Avg Elo: {entry['elo']:.1f}")

    print("Logs exported successfully.")
    print("Pushing final data to browser...")
    try:
        print("\n" + "="*50)
        print("TOURNAMENT DASHBOARD IS LIVE AT: http://localhost:5000")
        print("Press Ctrl+C to shut down the server and exit.")
        print("="*50 + "\n")
        # Keep the main thread alive so the daemonized Flask server can serve the UI and API
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down server gracefully...")
        
    print("Engine Shutdown Complete. Port 5000 formally released.")


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
