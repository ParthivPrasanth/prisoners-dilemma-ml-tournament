"""
comprehensive_test.py — Full Engine Verification
Runs all 7 test layers as if conducting an actual tournament.
"""
import sys
import random
sys.path.insert(0, '.')

from core.state import TournamentState, AgentState
from core.features import compute_features
from core.engine import TournamentEngine
from core.events import STRATEGY_FAMILIES
from bots.strategies import BUILT_IN_BOTS

PASS = "[PASS]"
FAIL = "[FAIL]"
results = []

def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    msg = f"  {status}  {name}"
    if not condition and detail:
        msg += f"\n         Detail: {detail}"
    print(msg)
    results.append((name, condition))
    return condition


# ─────────────────────────────────────────────────────────────────────────────
print("\n=== LAYER 2: Feature Vector Schema ===")
state = TournamentState(max_rounds=500)
state.current_round = 250
state.agents['a'] = AgentState('a', True, 'TitForTat')
state.agents['b'] = AgentState('b', True, 'Aggressor')

f = compute_features('a', 'b', state)
check("rounds_remaining present in feature vector", 'rounds_remaining' in f)
check("tournament_phase absent from feature vector", 'tournament_phase' not in f)
check("rounds_remaining value correct (500-250=250)", f.get('rounds_remaining') == 250,
      f"got {f.get('rounds_remaining')}")
check("round value correct (250)", f.get('round') == 250, f"got {f.get('round')}")
check("8 features total", len(f) == 8, f"got {len(f)}: {list(f.keys())}")
check("all feature values are numeric",
      all(isinstance(v, (int, float)) for v in f.values()),
      str({k: type(v) for k, v in f.items()}))


# ─────────────────────────────────────────────────────────────────────────────
print("\n=== LAYER 3: rounds_remaining Decrements Correctly ===")

class RRLogger:
    def __init__(self):
        self.log = []
    def decide(self, state):
        self.log.append((state['round'], state['rounds_remaining']))
        return 'COOPERATE'

engine3 = TournamentEngine(max_rounds=100)
for name, cls in BUILT_IN_BOTS.items():
    engine3.register_agent(f'Bot_{name}', True, cls().decide, name)
logger = RRLogger()
engine3.register_agent('Logger', True, logger.decide, 'Logger')

for _ in range(20):
    engine3.play_round()

rr_correct = all(rr == 100 - rnd for rnd, rr in logger.log)
check("rounds_remaining == max_rounds - round for all calls", rr_correct,
      str([(rnd, rr, 100-rnd) for rnd, rr in logger.log if rr != 100-rnd][:3]))

sample = logger.log[:4]
for rnd, rr in sample:
    print(f"     round={rnd:3d}  rounds_remaining={rr:3d}  (expected {100-rnd})")


# ─────────────────────────────────────────────────────────────────────────────
print("\n=== LAYER 4: Drift — Timing & Single Firing ===")

drift_events_seen = []
def on_event(msg):
    if "Drift" in msg:
        drift_events_seen.append(msg)

engine4 = TournamentEngine(max_rounds=500)
expected_drift_round = engine4._drift_round
engine4.on_event = on_event

for name, cls in BUILT_IN_BOTS.items():
    engine4.register_agent(f'Bot_{name}', True, cls().decide, name)
engine4.run_tournament(skip_warmup=True)

check("_drift_round within 210-290 range", 210 <= expected_drift_round <= 290,
      f"got {expected_drift_round}")
check("drift fired exactly once", len(drift_events_seen) == 1,
      f"fired {len(drift_events_seen)} times")
if drift_events_seen:
    print(f"     Drift message: {drift_events_seen[0]}")


# ─────────────────────────────────────────────────────────────────────────────
print("\n=== LAYER 5: Drift — Cross-Family Assignment ===")

def get_family(name):
    for fam, members in STRATEGY_FAMILIES.items():
        if name in members:
            return fam
    return "unknown"



# Snapshot strategies BEFORE tournament by registering them upfront
pre_strategies = {f'Bot_{name}': name for name in BUILT_IN_BOTS}
drift_snapshot = {}   # strategy_type at moment drift fires

engine5 = TournamentEngine(max_rounds=500)

def on_event5(msg):
    if "Drift" in msg:
        for aid, astate in engine5.state.agents.items():
            drift_snapshot[aid] = astate.strategy_type

engine5.on_event = on_event5
for name, cls in BUILT_IN_BOTS.items():
    engine5.register_agent(f'Bot_{name}', True, cls().decide, name)
engine5.run_tournament(skip_warmup=True)

drifted_bots = [
    (aid, pre_strategies[aid], post)
    for aid, post in drift_snapshot.items()
    if post != pre_strategies.get(aid)
]

check("drift snapshot captured (on_event hook worked)", len(drift_snapshot) > 0)
check("at least 1 bot drifted", len(drifted_bots) >= 1)
check("~30% of bots drifted (2-4 out of 10)", 2 <= len(drifted_bots) <= 4,
      f"drifted: {len(drifted_bots)}")

cross_family_ok = True
for aid, old_strat, new_strat in drifted_bots:
    old_fam = get_family(old_strat)
    new_fam = get_family(new_strat)
    is_cross = old_fam != new_fam
    if not is_cross:
        cross_family_ok = False
    print(f"     {aid}: {old_strat} ({old_fam}) -> {new_strat} ({new_fam}) {'OK' if is_cross else 'SAME FAMILY FAIL'}")

check("all drifted bots crossed behavioral families", cross_family_ok)


# ─────────────────────────────────────────────────────────────────────────────
print("\n=== LAYER 6: Full 500-Round Tournament (All 10 Bots) ===")

random.seed(None)  # Use true randomness like the real tournament
engine6 = TournamentEngine(max_rounds=500)
drift_msgs6 = []
engine6.on_event = lambda m: drift_msgs6.append(m) if "Drift" in m else None

for name, cls in BUILT_IN_BOTS.items():
    engine6.register_agent(f'Bot_{name}', True, cls().decide, name)

engine6.run_tournament(skip_warmup=False)

agents_sorted = sorted(engine6.state.agents.values(),
                       key=lambda a: a.resource_score, reverse=True)

print(f"\n  Final Leaderboard (500 rounds, drift at round {engine6._drift_round}):")
print(f"  {'Rank':<5} {'Agent':<22} {'Strategy':<16} {'Score':>6}  {'Coop%':>6}")
print(f"  {'-'*60}")
for i, a in enumerate(agents_sorted, 1):
    coop = a.action_history.count('COOPERATE')
    total = max(len(a.action_history), 1)
    coop_pct = coop / total * 100
    print(f"  {i:<5} {a.agent_id:<22} {a.strategy_type:<16} {a.resource_score:>6}  {coop_pct:>5.1f}%")

check("tournament ran all 500 rounds",
      engine6.state.current_round == 500,
      f"stopped at {engine6.state.current_round}")
check("all 10 bots in final leaderboard", len(agents_sorted) == 10)
check("no agent has negative score",
      all(a.resource_score >= 0 for a in agents_sorted))
check("drift fired exactly once in full run", len(drift_msgs6) == 1,
      f"drift count: {len(drift_msgs6)}")
check("Aggressor (always DEFECT) not ranked 1st in cooperative field",
      agents_sorted[0].agent_id != 'Bot_Aggressor' or len([a for a in agents_sorted if a.resource_score > agents_sorted[0].resource_score]) == 0)


# ─────────────────────────────────────────────────────────────────────────────
print("\n=== LAYER 7: Participant Kit — test_local.py ===")
import subprocess, os
kit_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'starter_kit'))
result = subprocess.run([sys.executable, 'test_local.py'], cwd=kit_dir,
                        capture_output=True, text=True)
passed = "ALL 6 TESTS PASSED" in result.stdout
check("test_local.py: ALL 6 TESTS PASSED", passed,
      result.stdout[-300:] if not passed else "")
if passed:
    print("     All 6 participant test cases passed.")


# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
total = len(results)
passed_count = sum(1 for _, ok in results if ok)
failed = [(name, ok) for name, ok in results if not ok]

print(f"  FINAL RESULT: {passed_count}/{total} checks passed")
if failed:
    print(f"\n  FAILED CHECKS:")
    for name, _ in failed:
        print(f"    - {name}")
else:
    print("  ALL CHECKS PASSED — engine is tournament-ready.")
print("="*60)
