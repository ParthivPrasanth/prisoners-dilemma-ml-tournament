# PD Engine — Change Log

> **Purpose:** This document tracks all changes made to the Prisoner's Dilemma engine
> to improve competition fairness, bot quality, and the participant experience.
> Written for teammate communication.

---

## Summary of Changes

Nine files were modified across two phases. No changes to sandbox, loader, server, or scoring.

| File | Phase | Nature of Change |
|:---|:---:|:---|
| `bots/strategies.py` | 1 | Bug fixes + 4 new bots (10 total) |
| `core/features.py` | 1 | Feature vector updated (8 features, swapped one) |
| `core/engine.py` | 1 | Drift timing randomized + state dicts updated |
| `core/events.py` | 1 | Drift made more dramatic (cross-family + neutral reset) |
| `main.py` | 1 | Total round count randomized ±50 |
| `scripts/generate_dataset.py` | 2 | Complete rewrite — real bots, TemporalSwitcher, CSV output |
| `starter_kit/my_agent.py` | 2 | Fixed feature docs and example logic |
| `starter_kit/test_local.py` | 2 | Fixed all 7 issues — correct features, initialize() hook |
| `tests/test_phase3.py` | 2 | Updated twice: IGNORE assertion, then drift-aware assertions |
| `tests/comprehensive_test.py` | 2 | New file — 7-layer full tournament verification suite |

---

## 1. `bots/strategies.py` — Bug Fixes & New Bots

### Bug Fix: `RandomBot`
**Before:** Randomly chose between `COOPERATE`, `DEFECT`, and `IGNORE`.  
**After:** Randomly chooses between `COOPERATE` and `DEFECT` only.  
**Why:** `IGNORE` was removed from the game engine. Including it caused RandomBot to
self-penalize (-1 per ignored interaction) roughly 33% of the time, making it artificially
weak and unrepresentative as an archetype.

---

### Bug Fix: `TitForTatBot` (2 bugs)
**Before:**
```python
if aggression > 0.4 or reputation > 0.6:
    return "DEFECT"
```
**After:**
```python
if cooperation_trend < 0.4 or aggression > 0.5 or reputation < 0.4:
    return "DEFECT"
```
**Why (Bug 1):** `reputation > 0.6` was backwards. High reputation means the opponent is
*highly cooperative* — a signal to cooperate, not defect. This caused TFT to defect
against its most cooperative opponents, resulting in 94.4% defection rate in the test
tournament (rank 22/24). Fixed to `reputation < 0.4`.

**Why (Bug 2):** Added `cooperation_trend` (last 10 rounds) as the primary signal, since
it's more reactive than the lifetime `aggression_score`. Helps TFT respond faster to
opponent behavior changes, especially post-drift.

---

### Bug Fix: `OpportunistBot`
**Before:**
```python
if state.get("noisy_reputation", 0.5) < 0.5:
    return "DEFECT"
return "COOPERATE"   # never reached
```
**After:**
```python
if reputation < 0.3:
    return "DEFECT"
return "COOPERATE"   # now correctly reachable
```
**Why:** Threshold of `0.5` on a `[0,1]` float with noise σ=0.12 fires ~50% of the time
randomly, making Opportunist effectively a near-always-defect bot. Changing to `0.3`
(well above the noise floor of ~0.12) means Opportunist only punishes genuinely
uncooperative opponents and cooperates with everyone else. This is the intended behavior.

---

### Removed: `HiddenStressTestBot`
**Why:** This bot won the test tournament (rank 1/24, score 1415) not by being clever
but by exploiting the finite-horizon problem: it always cooperated for exactly 250 rounds,
then always defected. ML agents had no way to compete against this because:
1. Their training data didn't teach them this timing exploit
2. Its betrayal was perfectly synchronized with the deterministic drift event at round 250

This made the competition feel unfair — participants couldn't do anything to beat it.
Replaced with `TitForTwoTatsBot`.

---

### New: `TitForTwoTatsBot`
**Strategy:** Only retaliates after *sustained* defection — requires both
`cooperation_trend < 0.3` AND `aggression_score > 0.45` to fire. A single noisy
defection (σ=0.12) is never enough to trigger punishment.

**Why:** More noise-resistant than standard TFT. In a tournament with noisy features,
vanilla TFT gets trapped in mutual defection spirals after a noise spike. T4T2 breaks
those spirals by demanding *two signals agree* before retaliating.

---

### New: `SuspiciousTFTBot`
**Strategy:** Defects for the first 10 rounds, then mirrors the opponent like standard TFT.

**Why:** Standard TFT is exploitable in round 1 — anyone can defect against a known
cooperator with zero risk. SuspiciousTFT front-loads skepticism. After round 10, it
behaves identically to TFT but cannot be exploited in the opening.

---

### New: `PavlovBot` (Win-Stay, Lose-Shift)
**Strategy:** Cooperates when the opponent has been cooperating recently
(`cooperation_trend > 0.6`). Defects when being exploited (`cooperation_trend < 0.4`).
Falls back to lifetime `aggression_score` for mixed signals.

**Why:** Classic WSLS is well-known to outperform TFT in noisy environments. If two
Pavlov bots accidentally defect due to noise, one will shift to cooperate (lose-shift),
breaking the spiral immediately. Much more resilient than TFT.

---

### New: `GenerousTFTBot`
**Strategy:** Mirrors the opponent but cooperates with 10% probability even when TFT
would defect ("forgiving" roll).

**Why:** The canonical noise-resistant strategy from Axelrod's follow-up tournaments.
The 10% forgiveness rate breaks mutual defection death spirals that vanilla TFT gets
stuck in. Particularly effective in a field with high noise (σ=0.12).

---

### New: `GrimTriggerBot`
**Strategy:** Cooperates until `aggression_score > 0.2`, then defects permanently.

**Why:** High deterrence strategy. The threshold 0.2 is noise-safe — a pure cooperator
reads at most ~0.12 after noise, giving a comfortable buffer before triggering.
Once triggered, it never forgives. Creates interesting interactions: cooperators thrive
against it, aggressive bots get permanently punished.

---

## 2. `core/features.py` — Feature Vector Update

### Removed: `tournament_phase`
**Before:** `"tournament_phase": "early" / "mid" / "late"`  
**After:** Removed entirely.  
**Why:** Fully redundant. It's just a bucketing of `round`. Any agent that uses
`tournament_phase` can achieve the same result from `round` and `rounds_remaining`.
Removing it keeps the vector clean with no information loss.

---

### Added: `rounds_remaining`
**Before:** Not present.  
**After:** `"rounds_remaining": state.max_rounds - state.current_round` (exact, no noise).  
**Why:** This is the most important feature addition. Without it, ML agents cannot learn
end-game strategy from training data — they don't know how close the game is to ending.
Adding it lets tree-based models (XGBoost, GBM) split on end-game thresholds and learn
to defect opportunistically when `rounds_remaining` is low. Also enables well-designed
heuristic bots to use explicit end-game logic if participants write hybrid agents.

**Final feature vector (8 features, same count as before):**
| Feature | Noisy? | Type |
|:---|:---:|:---|
| `aggression_score` | ✅ | Opponent lifetime defect rate |
| `cooperation_trend` | ✅ | Opponent coop rate, last 10 rounds |
| `volatility` | ✅ | Opponent behavior change frequency |
| `noisy_reputation` | ✅ | Opponent lifetime coop rate |
| `opponent_energy` | ❌ | Opponent raw resource score |
| `round` | ❌ | Current round number |
| `rounds_remaining` | ❌ | Rounds left in tournament *(NEW)* |
| `resource_percentile` | ✅ | Agent's own rank in field |

---

## 3. `core/engine.py` — Drift Timing & State Consistency

### Randomized Drift Round
**Before:** Drift fired at exactly `max_rounds // 2` (round 250 for a 500-round game).  
**After:** Drift fires at `random.randint(int(max_rounds * 0.42), int(max_rounds * 0.58))`
— somewhere between rounds 210–290 for a 500-round game. Computed once at `__init__`.

**Why:** The fixed round 250 allowed HiddenStressTestBot's betrayal to be perfectly
synchronized with the drift event. More generally, any participant who knew the timing
could design a bot to exploit it. Randomizing within a ±40 round window around the
midpoint makes timing unpredictable while keeping the spirit of a "mid-game event".

---

### Updated Warmup Dummy State
**Before:** Included `"tournament_phase": "warmup"`.  
**After:** Replaced with `"rounds_remaining": self.state.max_rounds`.  
**Why:** Consistency with the new feature vector. Participant agents that check for
`tournament_phase` in their `decide()` function would silently receive `None` — better
to have the warmup state exactly match what they'll see during the tournament.

---

### Updated Phantom Interaction Features
**Before:** Phantom feature dict included `tournament_phase`.  
**After:** Replaced with `rounds_remaining`.  
**Why:** Same consistency requirement. The odd-agent-out facing a phantom opponent
should receive the same feature schema as any real interaction.

---

## 4. `core/events.py` — Drift Spectacle Improvements

### Cross-Family Strategy Assignment
**Before:** New strategy was any random different strategy (could be nearly identical).  
**After:** New strategy must come from a behaviorally different family:

```python
STRATEGY_FAMILIES = {
    "aggressive":  ["Aggressor", "GrimTrigger"],
    "cooperative": ["Cooperator", "GenerousTFT", "Pavlov"],
    "adaptive":    ["TitForTat", "TitForTwoTats", "SuspiciousTFT"],
    "mixed":       ["Random", "Opportunist"],
}
```

**Why:** Prevents boring drift (Aggressor → GrimTrigger, essentially the same behavior).
Guarantees a dramatic personality flip visible on the leaderboard — an always-defecting
bot suddenly becomes cooperative, or vice versa. Pure spectacle, but good spectacle.

---

### Neutral History Reset
**Before:** Drifted bots had `reputation_score = 0.0` after reset, making them look
identical to brand-new always-cooperative bots.  
**After:** Reset to a synthetic 1/2 prior: `_coop_count = 1`, `_total_count = 2`,
`reputation_score = 0.5`.  
**Why:** A reputation of 0.0 was being misread by opponent agents as "fully trustworthy"
(no defections ever recorded), even for agents that had been aggressive for 200 rounds.
Resetting to 0.5 signals "unknown/neutral" which is more honest about the uncertainty.

---

## 5. `main.py` — Randomized Tournament Length

**Before:** Tournament always ran for exactly `args.rounds` (default 500).  
**After:** Tournament runs for `random.randint(args.rounds - 50, args.rounds + 50)`.
Randomization happens **before** `random.seed(42)` so it's truly random each execution,
while internal pairing logic remains deterministic.

**Why:** Knowing the exact end round lets any bot implement a simple timing exploit:
cooperate for the first N-1 rounds, defect on the last round. In a finite-horizon game,
this is the dominant "rational" strategy and it cascades backwards (defect last N rounds,
etc.). Making the endpoint uncertain forces all agents to treat every round as potentially
the last, which rewards genuine game-theoretic reasoning over pure timing.

For multi-run tournaments (`--runs N`), all N runs use the same randomized `max_rounds`
for consistent score averaging.

---

## What Has NOT Changed

- Payoff matrix: `(C,C)=+3, (C,D)=0/+5, (D,D)=+1`
- Noise injection: σ=0.12 throughout
- Sandbox, loader, runner, scoring (Elo)
- Server / frontend
- Drift still only affects built-in bots (not participant agents)
- Drift still fires exactly once per tournament

---

## 6. `scripts/generate_dataset.py` — Complete Rewrite (Phase 2)

### Approach Change: Synthetic Archetypes → Real Built-in Bots

**Before:** Used a `ParameterizedAgent` class with 5 hand-crafted archetypes (Aggressor,
NoisyTFT, Opportunist, DefensiveStabilizer, AdaptiveShifter) that approximated bot
behaviors with randomized parameters.

**After:** Uses the actual `BUILT_IN_BOTS` (all 10 tournament bots) directly as opponents,
plus a dataset-only `TemporalSwitcherBot` (8 instances). Total agent pool: 18 agents.

**Why:** Perfect feature alignment — `compute_features()` is the exact same function
used in the live tournament. No approximation gap. Models train against the actual
opponents they will face. Simpler codebase (no separate archetype system).

---

### New Bot: `TemporalSwitcherBot` (Dataset-Only)

A new bot class defined **only inside `generate_dataset.py`**. Never imported by
`strategies.py` and never added to the live tournament.

**Purpose:** Generate training rows where `rounds_remaining` is the decisive
feature — teaching ML models to reason about end-game timing.

**Behavior:**
- `rounds_remaining > switch_threshold` (randomized 60–150) → cooperates at 80–95%
- `rounds_remaining <= switch_threshold` → defects at 75–90%

8 instances with different `switch_threshold` values create a spectrum of timing behaviors.

---

### Fixed: `get_optimal_response()` — Silent Bug

**Before:** Used `state.get("tournament_phase", "early")` which always returned `"early"`
after Phase 1 removed `tournament_phase` from the feature vector. All late-game DEFECT
labels for NoisyTFT, Opportunist, and DefensiveStabilizer were permanently wrong.

**After:** Uses `rounds_remaining < 100` as the late-game threshold. Updated for all
11 opponent types (10 built-in bots + TemporalSwitcher).

---

### Output Format: Clean CSV

**Before:** JSON file with nested `features` dict + `opponent_type` + `opponent_next_action` metadata.

**After:** Flat CSV with 8 feature columns + `optimal_response` only. No metadata.

```
aggression_score, cooperation_trend, volatility, noisy_reputation,
opponent_energy, round, rounds_remaining, resource_percentile, optimal_response
```

Output path: `starter_kit/training_data.csv`

**Generated dataset stats:**
- Total rows: **54,000** (3 runs × 9,000 interactions × 2 datapoints)
- COOPERATE labels: 64.4%
- DEFECT labels: 35.6%
- Late-game rows (`rounds_remaining < 100`): DEFECT rate = **99.5%** ✅

---

### Randomized Game Length

```python
max_rounds = random.randint(450, 550)   # matches live engine
```

Each of the 3 simulation runs uses a different randomized `max_rounds`, ensuring
`rounds_remaining` values in training data span the full 450–550 range.

---

## 7. `starter_kit/my_agent.py` — Template Fix (Phase 2)

### Fixed: Valid Return Values
**Before:** Documented `"IGNORE"` as a valid return value.
**After:** Corrected to `"COOPERATE"` or `"DEFECT"` only. `IGNORE` is not a valid action.

### Fixed: Feature Documentation
**Before:** Documented wrong/missing keys:
- `max_rounds` (does not exist in state)
- `my_energy` (does not exist in state)
- Missing: `cooperation_trend`, `volatility`, `rounds_remaining`, `resource_percentile`

**After:** Complete and correct feature table with all 8 keys, types, noise flags, and descriptions.

### Updated: Example Logic
**Before:** `if reputation > 0.5: return "COOPERATE"` — the same old buggy TFT logic.

**After:** Demonstrates `rounds_remaining` for end-game reasoning:
```python
if rounds_remaining < 50:
    return "DEFECT"   # cash out late
if aggression > 0.6 or reputation < 0.3:
    return "DEFECT"   # punish aggressors
return "COOPERATE"
```

---

## 8. `starter_kit/test_local.py` — Participant Tester Fix (Phase 2)

Seven bugs fixed in the local testing script that participants run to verify their agent
before submitting.

| # | Line | Bug | Fix |
|:---:|:---|:---|:---|
| 1 | 23 | `VALID_ACTIONS` included `"IGNORE"` | Removed — only `COOPERATE`/`DEFECT` valid |
| 2 | All states | `"max_rounds"` key in every state | Removed — does not exist in live feature vector |
| 3 | All states | `"my_energy"` key in every state | Removed — does not exist in live feature vector |
| 4 | All states | Missing 4 features: `cooperation_trend`, `volatility`, `rounds_remaining`, `resource_percentile` | All added to every test state |
| 5 | All states | `opponent_energy` values up to 5000 (impossible — max ~1600 after 500 rounds) | Corrected to realistic values |
| 6 | 179 | Soft timeout warning at 3.0s | Changed to 5.0s to match live engine default |
| 7 | 222 | `initialize()` hook never called | Added — mirrors exactly what the live engine does |

### Updated Test Cases (6 total, up from 5)

| Test | `round` | `rounds_remaining` | Scenario |
|:---|:---:|:---:|:---|
| Warmup | -1 | 500 | Engine pre-flight (maches warmup dummy state) |
| Early game | 5 | 495 | Neutral opponent, game just started |
| Mid game (aggressor) | 250 | 250 | High aggression, low cooperation trend |
| Mid game (cooperator) | 250 | 250 | Low aggression, high cooperation trend |
| Late game cliff | 465 | 35 | `rounds_remaining < 50` — tests end-game logic |
| Final round | 500 | 0 | Pure defector, tournament over |

---

## 9. `tests/test_phase3.py` — Test Fix (Phase 2)

**Bug:** Lines 43-45 asserted that `RandomBot` produces `IGNORE` actions:
```python
assert 0.1 <= i_rate <= 0.6   # always fails now — i_rate is always 0.0
```

**Fix:** Replaced with a check that `RandomBot` only produces `COOPERATE` or `DEFECT`,
and that their rates sum to exactly 1.0 (no IGNORE):
```python
assert c_rate + d_rate == 1.0, "RandomBot should only produce COOPERATE or DEFECT"
```

**Why it broke:** `RandomBot` previously included `IGNORE` in its random pool.
Phase 1 removed `IGNORE` from the valid action set, so the assertion was stale.

**Second update (drift-aware):** The assertion `d_rate == 1.0` for Aggressor also broke
because drift now fires during the 200-round test window (at round ~84–116). A drifted
Aggressor can become a Cooperator, making `d_rate == 1.0` impossible. Assertions updated
to check the **current `strategy_type`** (post-drift) rather than the original bot name,
and thresholds changed from exact (`== 1.0`) to majority (`> 0.5`). The hard universal
check `i_rate == 0.0` (no IGNORE ever) remains exact and non-negotiable.

---

## 10. `tests/comprehensive_test.py` — New 7-Layer Verification Suite (Phase 2)

New test file created to verify the full engine end-to-end as if running an actual tournament.
Passed **19/19 checks** on first run after fixes.

| Layer | What Is Tested |
|:---:|:---|
| 1 | All 10 bots load, warmup correctly, IGNORE rate = 0 for all |
| 2 | Feature vector schema: `rounds_remaining` present, `tournament_phase` absent, 8 features, all numeric |
| 3 | `rounds_remaining` == `max_rounds - round` for every decide() call |
| 4 | Drift fires exactly once, at `_drift_round` which is within 210–290 |
| 5 | Drifted bots all crossed behavioral families (no same-family drift); snapshot via `on_event` hook |
| 6 | Full 500-round tournament completes: 10 bots, all positive scores, drift fires once |
| 7 | `starter_kit/test_local.py` passes all 6 participant test cases (subprocess validation) |

**Sample Layer 5 output (one run):**
```
 Bot_Aggressor:    Aggressor (aggressive)  -> Random (mixed)       OK
 Bot_Random:       Random (mixed)          -> Pavlov (cooperative)  OK
 Bot_SuspiciousTFT: SuspiciousTFT (adaptive) -> Aggressor (aggressive) OK
```
All 3 drifted bots confirmed cross-family.

**To run:**
```bash
python tests/comprehensive_test.py
```
Expected output: `FINAL RESULT: 19/19 checks passed`

