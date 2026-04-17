import json
import os
import re
from datetime import datetime
from core.state import TournamentState

_MAX_LOG_SETS = 10   # FIX 17: Keep at most this many timestamped log sets


class TournamentLogger:
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = log_dir
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)

        # FIX 17: Rotate out old log sets before creating new ones
        self._cleanup_old_logs()

        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.current_run = 1
        self.set_run(1)

    def set_run(self, run_id: int):
        """Sets the current run ID and updates file paths accordingly."""
        self.current_run = run_id
        suffix = f"_run{run_id}" if run_id > 1 else "" # keep run 1 as default for backward compat
        
        self.events_file = os.path.join(self.log_dir, f"events_{self.timestamp}{suffix}.jsonl")
        self.leaderboard_file = os.path.join(self.log_dir, f"leaderboard_{self.timestamp}{suffix}.csv")
        self.summary_file = os.path.join(self.log_dir, f"summary_{self.timestamp}{suffix}.json")
        self.interactions_file = os.path.join(self.log_dir, f"interactions_{self.timestamp}{suffix}.jsonl")
        self.rounds_file = os.path.join(self.log_dir, f"rounds_{self.timestamp}{suffix}.jsonl")

    def _cleanup_old_logs(self):
        """
        FIX 17: Removes old log files so the /logs directory doesn't grow forever.
        Keeps only the _MAX_LOG_SETS most recent timestamp groups.
        """
        try:
            all_files = os.listdir(self.log_dir)
            # Collect all unique timestamps embedded in log filenames
            timestamps = set()
            for f in all_files:
                m = re.search(r"(\d{8}_\d{6})", f)
                if m:
                    timestamps.add(m.group(1))

            sorted_ts = sorted(timestamps)
            # Any timestamps beyond the keep window are expired
            expired = sorted_ts[:-_MAX_LOG_SETS] if len(sorted_ts) >= _MAX_LOG_SETS else []

            for ts in expired:
                for f in all_files:
                    if ts in f:
                        try:
                            os.remove(os.path.join(self.log_dir, f))
                        except OSError:
                            pass  # File already deleted or locked — skip silently
        except Exception:
            pass  # Log cleanup must never crash the engine

    def log_event(self, event_type: str, details: dict):
        event = {
            "timestamp": datetime.now().isoformat(),
            "type": event_type,
            "details": details,
        }
        with open(self.events_file, "a") as f:
            f.write(json.dumps(event) + "\n")

    def log_interaction(self, round_num: int, agent1_id: str, action1: str, payoff1: int, elo_before1: float, elo_after1: float, agent2_id: str, action2: str, payoff2: int, elo_before2: float, elo_after2: float, interaction_type: str):
        record = {
            "round": round_num,
            "interaction_type": interaction_type,
            "agent1": agent1_id,
            "agent1_action": action1,
            "agent1_payoff": payoff1,
            "agent1_elo_before": elo_before1,
            "agent1_elo_after": elo_after1,
            "agent2": agent2_id,
            "agent2_action": action2,
            "agent2_payoff": payoff2,
            "agent2_elo_before": elo_before2,
            "agent2_elo_after": elo_after2
        }
        with open(self.interactions_file, "a") as f:
            f.write(json.dumps(record) + "\n")

    def log_round_snapshot(self, round_num: int, agents_dict: dict):
        agents_data = []
        for a in agents_dict.values():
            agents_data.append({
                "agent_id": a.agent_id,
                "score": a.resource_score,
                "elo": a.elo_rating,
                "reputation": a.reputation_score,
                "total_coops": a.action_history.count("COOPERATE"),
                "total_defects": a.action_history.count("DEFECT"),
                "total_ignores": a.action_history.count("IGNORE")
            })
        record = {
            "round": round_num,
            "agents": agents_data
        }
        with open(self.rounds_file, "a") as f:
            f.write(json.dumps(record) + "\n")

    def export_leaderboard(self, state: TournamentState):
        agents = sorted(
            state.agents.values(), key=lambda a: a.resource_score, reverse=True
        )
        with open(self.leaderboard_file, "w") as f:
            f.write("agent_id,identity,current_strategy,is_bot,score,elo,reputation,adaptability\n")
            for a in agents:
                adaptability = a.get_adaptability_score()
                f.write(
                    f"{a.agent_id},{a.original_strategy},{a.strategy_type},{a.is_bot},"
                    f"{a.resource_score},{a.elo_rating:.2f},"
                    f"{a.reputation_score:.2f},{adaptability:.2f}\n"
                )

    def export_summary(self, state: TournamentState):
        summary = {
            "max_rounds": state.max_rounds,
            "final_round": state.current_round,
            "agents": [],
        }
        for a in state.agents.values():
            summary["agents"].append({
                "agent_id": a.agent_id,
                "original_strategy": a.original_strategy,
                "current_strategy": a.strategy_type,
                "is_bot": a.is_bot,
                "final_score": a.resource_score,
                "elo_rating": a.elo_rating,
                "total_coops": a.action_history.count("COOPERATE"),
                "total_defects": a.action_history.count("DEFECT"),
                "total_ignores": a.action_history.count("IGNORE"),
                "adaptability_score": a.get_adaptability_score(),
            })

        summary["pairwise"] = {}
        for pair, history in state.pairwise_history.items():
            agent1, agent2 = pair
            from core.game import resolve_interaction
            p1_net = 0
            wins1 = losses1 = draws = 0
            for a1_action, a2_action in history:
                p1, p2 = resolve_interaction(a1_action, a2_action)
                p1_net += p1
                if p1 > p2:
                    wins1 += 1
                elif p1 < p2:
                    losses1 += 1
                else:
                    draws += 1
            
            summary["pairwise"][f"{agent1} vs {agent2}"] = {
                "wins": wins1,
                "losses": losses1,
                "draws": draws,
                "net_payoff": p1_net
            }
            summary["pairwise"][f"{agent2} vs {agent1}"] = {
                "wins": losses1,
                "losses": wins1,
                "draws": draws,
                "net_payoff": sum(resolve_interaction(a2_act, a1_act)[0] for a1_act, a2_act in history)
            }

        with open(self.summary_file, "w") as f:
            json.dump(summary, f, indent=2)
