import os
import sys
import time
import argparse

# Ensure core imports work by adding project root to paths
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from sandbox.loader import load_agent_filepaths, _SUSPICIOUS_PATTERNS
from sandbox.runner import PersistentAgentRunner

TIMEOUT_SEC = 7.0
NEAR_TIMEOUT_SEC = 5.25
MAX_MEMORY_MB = 512

VALID_ACTIONS = {"COOPERATE", "DEFECT", "IGNORE"}

def run_agent_core(p_runner: PersistentAgentRunner, state: dict) -> dict:
    """Core execution wrapper measuring latency and catching errors."""
    start_time = time.perf_counter()
    action = None
    error = None
    timeout_flag = False
    
    try:
        action = p_runner(state, raise_on_error=True)
    except TimeoutError:
        timeout_flag = True
    except Exception as e:
        error = str(e)
        
    latency = time.perf_counter() - start_time
    
    return {
        "action": action,
        "latency": latency,
        "timeout": timeout_flag,
        "error": error
    }

def scan_patterns(team_dir: str) -> list:
    """Scan agent file for suspicious patterns."""
    agent_file = os.path.join(team_dir, "my_agent.py")
    if not os.path.exists(agent_file):
        return []
    try:
        with open(agent_file, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        return [p for p in _SUSPICIOUS_PATTERNS if p in content]
    except Exception:
        return []

def main():
    parser = argparse.ArgumentParser(description="Trust Fall - Organizer Warmup Validator")
    parser.add_argument("--agents-dir", type=str, default="submissions", help="Directory containing agents")
    args = parser.parse_args()
    
    agents_dir_path = os.path.join(PROJECT_ROOT, args.agents_dir)
    teams = load_agent_filepaths(agents_dir_path)
    
    if not teams:
        print(f"No agents found in {agents_dir_path}.")
        return

    print(f"Starting warmup validation for {len(teams)} agents...\n")
    
    for team_id, team_dir in teams.items():
        print(f"==============================")
        print(f"TEAM: {team_id}")
        
        # 1. Static Scan
        flagged_patterns = scan_patterns(team_dir)
        
        # Initialize tracking metrics
        runs_total = 0
        timeouts = 0
        crashes = 0
        invalid_outputs = 0
        
        latencies_cold = []
        latencies_steady = []
        latencies_stress = []
        near_timeouts = 0
        max_latency = 0.0
        
        # Base state
        state = {
            "round": 1,
            "max_rounds": 500,
            "opponent_energy": 100,
            "my_energy": 100,
            "match_history": [],
            "noisy_reputation": 0.0,
            "aggression_score": 0.0
        }

        sandbox_failure = False
        
        # We need a persistent runner per agent
        p_runner = PersistentAgentRunner(team_dir, team_id, timeout=TIMEOUT_SEC, max_memory_mb=MAX_MEMORY_MB, reset_interval=70)

        # Phase A: Cold Start (5 calls)
        for i in range(5):
            res = run_agent_core(p_runner, state)
            runs_total += 1
            latencies_cold.append(res["latency"])
            
            if res["timeout"]: timeouts += 1
            if res["error"]:
                crashes += 1
                if i == 0: sandbox_failure = True
            
            if res["action"] not in VALID_ACTIONS and res["error"] is None and not res["timeout"]:
                invalid_outputs += 1

        # Phase B: Steady State (20 calls)
        for i in range(20):
            res = run_agent_core(p_runner, state)
            runs_total += 1
            latencies_steady.append(res["latency"])
            if res["latency"] > max_latency: max_latency = res["latency"]
            if res["latency"] > NEAR_TIMEOUT_SEC: near_timeouts += 1
            
            if res["timeout"]: timeouts += 1
            if res["error"]: crashes += 1
            if res["action"] not in VALID_ACTIONS and res["error"] is None and not res["timeout"]:
                invalid_outputs += 1
                
        # Phase C: Stress Phase (25 calls repeated quickly)
        for i in range(25):
            res = run_agent_core(p_runner, state)
            runs_total += 1
            latencies_stress.append(res["latency"])
            if res["latency"] > max_latency: max_latency = res["latency"]
            if res["latency"] > NEAR_TIMEOUT_SEC: near_timeouts += 1
            
            if res["timeout"]: timeouts += 1
            if res["error"]: crashes += 1
            if res["action"] not in VALID_ACTIONS and res["error"] is None and not res["timeout"]:
                invalid_outputs += 1
                
        # Basic Matchup Sanity (5 calls matching Random/Defect)
        for i in range(5):
            state["match_history"].append({"mine": "COOPERATE", "opponent": "DEFECT"})
            res = run_agent_core(p_runner, state)
            if res["timeout"]: timeouts += 1
            if res["error"]: crashes += 1
            if res["action"] not in VALID_ACTIONS and res["error"] is None and not res["timeout"]:
                invalid_outputs += 1
                
        p_runner.close()
                
        # Calculate derived metrics
        avg_steady_latency = sum(latencies_steady) / len(latencies_steady) if latencies_steady else 0.0
        avg_stress_latency = sum(latencies_stress) / len(latencies_stress) if latencies_stress else 0.0
        avg_cold_latency = sum(latencies_cold) / len(latencies_cold) if latencies_cold else 0.0
        
        # Stability degradation check
        is_stable = True
        if avg_stress_latency > avg_steady_latency * 1.5 and avg_stress_latency > 0.5:
            is_stable = False
        if crashes > 0 or timeouts > 5:
            is_stable = False
            
        # CLASSIFICATION LOGIC
        status = "PASS"
        if crashes > (runs_total * 0.05):
            status = "FAIL"
        elif timeouts > (runs_total * 0.20):
            status = "FAIL"
        elif sandbox_failure:
            status = "FAIL"
        elif not is_stable and crashes > 0:
            status = "FAIL"
        elif timeouts > 0 or near_timeouts > 0 or flagged_patterns or not is_stable or invalid_outputs > 0:
            status = "WARNING"
            
        if status == "PASS" and max_latency > NEAR_TIMEOUT_SEC:
            status = "WARNING"

        runs_successful = runs_total - timeouts - crashes

        # Format output
        print(f"STATUS: {status}\n")
        
        print("Execution:")
        print(f" {'[OK]' if runs_successful == runs_total else '[WARN]'} Runs: {runs_successful}/{runs_total}")
        print(f" {'[WARN]' if timeouts > 0 else '[OK]'} Timeouts: {timeouts}")
        print(f" {'[FAIL]' if crashes > 0 else '[OK]'} Crashes: {crashes}")
        print()
        
        print("Performance:")
        print(f" Avg: {avg_steady_latency * 1000:.1f} ms")
        print(f" Max: {max_latency:.2f} s")
        print(f" Near-timeouts: {near_timeouts}")
        print(f" Cold start avg: {avg_cold_latency:.2f} s")
        print()
        
        print("Stability:")
        print(f" {'[OK] Stable' if is_stable else '[FAIL] Unstable'}")
        print()
        
        print("Output:")
        print(f" {'[OK] Valid' if invalid_outputs == 0 else '[FAIL] Invalid outputs: ' + str(invalid_outputs)}")
        print()
        
        print("Security:")
        if flagged_patterns:
            print(f" [WARN] Suspicious patterns: {flagged_patterns}")
        else:
            print(f" [OK] Clean")
        print()

if __name__ == "__main__":
    main()
