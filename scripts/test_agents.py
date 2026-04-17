"""
Run every agent through:
  1. The warmup probe (round=-1, minimal state, as the engine sends it)
  2. A normal mid-game state
  3. An endgame state
And verify the return value is exactly "COOPERATE" or "DEFECT".
"""
import os
import sys
import importlib.util
import traceback

BASE = r"C:\Users\parth\Downloads\TrustFall Submissions Cleaned"
VALID = {"COOPERATE", "DEFECT"}

# Warmup: engine sends round=-1; participant guide says some keys may be missing
WARMUP_STATE   = {"round": -1}
MIDGAME_STATE  = {
    "aggression_score": 0.4, "cooperation_trend": 0.6, "volatility": 0.3,
    "noisy_reputation": 0.6, "opponent_energy": 350, "round": 100,
    "rounds_remaining": 400, "resource_percentile": 0.5,
}
ENDGAME_STATE  = {
    "aggression_score": 0.4, "cooperation_trend": 0.5, "volatility": 0.3,
    "noisy_reputation": 0.5, "opponent_energy": 800, "round": 460,
    "rounds_remaining": 40, "resource_percentile": 0.5,
}

SCENARIOS = [
    ("Warmup  (round=-1, sparse state)", WARMUP_STATE),
    ("Midgame (round=100, full state)  ", MIDGAME_STATE),
    ("Endgame (round=460, rl=40)       ", ENDGAME_STATE),
]

results = []

for team in sorted(os.listdir(BASE)):
    team_dir = os.path.join(BASE, team)
    if not os.path.isdir(team_dir):
        continue
    agent_file = os.path.join(team_dir, "my_agent.py")
    if not os.path.exists(agent_file):
        results.append((team, [("SKIP", "no my_agent.py", "")]))
        continue

    team_results = []

    # Load the module fresh
    try:
        spec = importlib.util.spec_from_file_location("agent", agent_file,
                   submodule_search_locations=[team_dir])
        mod = importlib.util.module_from_spec(spec)
        sys.path.insert(0, team_dir)
        spec.loader.exec_module(mod)
        sys.path.pop(0)
    except Exception as e:
        results.append((team, [("LOAD_ERROR", str(e)[:120], "")]))
        continue

    # Call initialize() if present
    init_err = None
    if hasattr(mod, "initialize"):
        try:
            mod.initialize()
        except Exception as e:
            init_err = str(e)[:120]

    if init_err:
        team_results.append(("INIT_ERROR", init_err, ""))

    # Run each scenario
    for label, state in SCENARIOS:
        try:
            result = mod.decide(dict(state))  # pass a copy
            if result in VALID:
                status = "OK"
                detail = result
            else:
                status = "BAD_RETURN"
                detail = repr(result)
        except Exception as e:
            status = "CRASH"
            detail = traceback.format_exc().strip().split("\n")[-1][:120]
        team_results.append((status, label, detail))

    results.append((team, team_results))

# ── Print report ─────────────────────────────────────────────────────────────
print("=" * 75)
print("LIVE EXECUTION TEST — All 18 Agents")
print("=" * 75)

critical = []
ok_teams = []

for team, res in results:
    has_issue = any(s not in ("OK",) for s, _, _ in res)
    if has_issue:
        critical.append((team, res))
    else:
        ok_teams.append(team)

print(f"\nPASSING ({len(ok_teams)}):")
for t in ok_teams:
    print(f"   [OK] {t}")

print(f"\nISSUES ({len(critical)}):")
for team, res in critical:
    print(f"\n   [{team}]")
    for status, label, detail in res:
        tag = "OK  " if status == "OK" else "FAIL"
        print(f"     [{tag}] [{status}] {label}")
        if detail and status != "OK":
            print(f"          -> {detail}")

print("\n" + "=" * 75)
print(f"Summary: {len(ok_teams)} passing, {len(critical)} with issues")
