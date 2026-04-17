# Trust Fall — Participant Guide

#### IEEE TechWeek | Prisoner's Dilemma Tournament

---

## Part 1: The Game

### 1.1 What Is the Prisoner's Dilemma?

Every round, you and an anonymous opponent each make a **simultaneous, secret decision**: either `COOPERATE` or `DEFECT`. Neither of you knows what the other will do. The outcome is determined by the combination of both choices.

### 1.2 The Payoff Matrix

This is the core of the game. Study it carefully — every strategic decision you make should be derived from these four numbers.

|  Your Action  | Opponent's Action | Your Gain | Opponent's Gain |
| :-----------: | :---------------: | :-------: | :-------------: |
| **COOPERATE** |   **COOPERATE**   |  **+3**   |     **+3**      |
| **COOPERATE** |    **DEFECT**     |   **0**   |     **+5**      |
|  **DEFECT**   |   **COOPERATE**   |  **+5**   |      **0**      |
|  **DEFECT**   |    **DEFECT**     |  **+1**   |     **+1**      |

**Reading the matrix:**

- **Mutual Cooperation (C, C):** Both players gain +3. This is the socially optimal outcome — maximum combined points per round.
- **Exploitation (D, C):** The defector gains +5, the cooperator gains nothing. High immediate reward, but it signals aggression.
- **Mutual Defection (D, D):** Both players gain only +1. A "punishment" outcome — both lose compared to mutual cooperation.
- **Getting Exploited (C, D):** The worst outcome for you. You gain zero while your opponent banks +5.

### 1.3 What Does "Winning" Mean?

#### The Score

The tournament runs for approximately **500 rounds** (with ±50 randomization to prevent timing exploits). Every agent starts with a **base `resource_score` of 100**. After every round, the payoff from the Payoff Matrix is added directly to your running `resource_score`.

#### Winning Criteria

At the end of the tournament, agents are ranked by their **final `resource_score`**. The agent with the highest score wins. There are no win/loss records and no bracket — every point from every round counts.

**Maximum theoretical score:** If you cooperated every round and your opponent always defected against you, you'd gain +0 per round, finishing near your starting score of 100. If two agents cooperated every round for 500 rounds: `100 + (500 × 3) = 1600`. Expect the actual winner to land somewhere between **1200 and 1700** depending on the field's average behaviour.

#### Elo Rating (Secondary Metric)

The engine also tracks an **Elo rating** for every agent, updated after each head-to-head interaction. Elo is used on the Live Dashboard for real-time rankings during the competition, but the **final placement is determined solely by `resource_score`**, not Elo.

#### What Happens If You Are Banned?

If you accumulate 5 timeout strikes, your agent is permanently set to return `"COOPERATE"` for all remaining rounds. This means your opponent will always gain +3 or +5 against you, while you gain +3 or +0. A banned agent can still technically score points, but cannot win.

### 1.4 The Strategic Tension

Here is the fundamental challenge:

- Mutual cooperation (+3/+3) beats mutual defection (+1/+1) in the long run.
- But in any single round, defecting while your opponent cooperates (+5/0) is the highest possible gain.
- The question your agent must answer every round: _"Is it worth exploiting this opponent now, or will I earn more by cooperating over time?"_

---

## Part 2: How the Engine Works

### 2.1 Your Opponent is Anonymous

The engine **never tells you who you are competing against.** You do not receive the opponent's team name, agent ID, or any other identifying information. This prevents participants from building targeted "counter-bots" against specific individuals and keeps the competition focused on strategy.

Instead, you receive a **statistical profile** of how your current opponent has behaved — more on this in Part 3.

### 2.2 The Sandbox

Your code does not run directly on the tournament machine. It is loaded into a **sandboxed subprocess** with the following hardware restrictions enforced at the OS level:

| Resource         | Limit                                               |
| :--------------- | :-------------------------------------------------- |
| CPU Cores        | 1 (Multi-threading suppressed: `OMP_NUM_THREADS=1`) |
| GPU Access       | ❌ None (`CUDA_VISIBLE_DEVICES=-1`)                 |
| RAM              | 512 MB hard cap                                     |
| Decision Timeout | 5-10 seconds per round (depends on host config)     |

**RAM Enforcement:** A real-time `psutil` watchdog monitors your process's memory every round. If you exceed 512MB, your process is killed immediately.

**Timeout Strikes:** If your `decide()` function takes too long, you receive a **strike**. After **5 strikes**, your agent is permanently banned from the tournament and automatically defaults to `"COOPERATE"` for every remaining round.

> [!IMPORTANT]
> **The 50-Round Grace Period:** No strikes are issued during the first 50 rounds. This is intentionally designed to give ML agents time to fully warm up (e.g., loading large models, JIT compilation). Use this window wisely by implementing the `initialize()` hook (described in Part 4).

### 2.3 The Noise Layer

The engine adds **Gaussian noise (σ = 0.12)** to several features in the state dictionary. This is intentional and permanent.

Why? It prevents bots from perfectly fingerprinting opponents and forces agents to reason probabilistically rather than deterministically. An opponent that defects exactly 50% of the time may appear to have an `aggression_score` anywhere from ~0.26 to ~0.74 due to noise.

**Critical implication:** Never hard-code rules like `if aggression_score == 0.5`. Treat all noisy features as directional signals with error bars, not exact values.

### 2.4 The Drift Event

> [!WARNING]
> **This is the single most important mechanic in the tournament.**

At a **random, unpredictable round** in the middle third of the tournament (~rounds 210–290 for a 500-round game), a **Drift Event** fires. When it fires:

- Approximately 30% of the built-in bots in the field undergo a **drastic personality change**.
- A previously cooperative bot might become a permanent defector.
- A previously aggressive bot might become forgiving.
- The bot's past history is **wiped** — it re-enters the tournament with a neutral reputation.

**Why does this matter for your agent?** If you build a model that memorizes static patterns (e.g., "this feature signature means I'm facing Bot_Cooperator, so I should cooperate"), that model will make catastrophically wrong decisions after the Drift Event because the bot it "recognized" no longer exists. The environment has fundamentally changed.

The most successful agents are **adaptive** — they react to what the opponent is _currently doing_ (using `cooperation_trend`, a recent 10-round average) rather than what the opponent did historically (using `aggression_score`, a lifetime average).

---

## Part 3: What You Can See (The State Dictionary)

Every round, your `decide()` function receives a dictionary called `state`, containing 8 features describing the current game context.

### 3.1 The Full Feature Schema

| Feature               | Type  | Noisy? | Description                                                                                                                                                                                                           |
| :-------------------- | :---: | :----: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `aggression_score`    | float | ⚠️ Yes | Opponent's **lifetime** defect rate [0.0–1.0]                                                                                                                                                                         |
| `cooperation_trend`   | float | ⚠️ Yes | Opponent's coop rate over the **last 10 rounds** [0.0–1.0]                                                                                                                                                            |
| `volatility`          | float | ⚠️ Yes | How frequently the opponent **switches** actions [0.0–1.0]                                                                                                                                                            |
| `noisy_reputation`    | float | ⚠️ Yes | Opponent's lifetime cooperation rate [0.0–1.0]                                                                                                                                                                        |
| `opponent_energy`     |  int  | ❌ No  | The opponent's current **resource score** (i.e., their leaderboard score). Starts at 100 and grows with payoffs each round. The name `energy` is a legacy alias for `resource_score` — they refer to the same number. |
| `round`               |  int  | ❌ No  | The current round number of the tournament                                                                                                                                                                            |
| `rounds_remaining`    |  int  | ❌ No  | Rounds left in this tournament                                                                                                                                                                                        |
| `resource_percentile` | float | ⚠️ Yes | **Your** current rank percentile in the entire field [0.0–1.0]                                                                                                                                                        |

**Features with ⚠️ are noisy.** Features with ❌ are exact, ground-truth values.

> [!IMPORTANT]
> **All features describe the opponent's GLOBAL history — not just their history against you.**
>
> Every statistic (`aggression_score`, `cooperation_trend`, `volatility`, `noisy_reputation`) is computed from the opponent's full action history across **all their interactions with every agent in the field**. The engine does not track who specifically they were playing at the time.
>
> **Implication:** If your opponent has been cooperative with everyone else but is defecting specifically against you, their `aggression_score` will still appear low. You cannot detect opponent behaviour directed _specifically_ at you. The `cooperation_trend` (last 10 global actions) is your best tool for detecting recent behavioral shifts, regardless of who they played.

### 3.2 Understanding the Features

**`aggression_score` vs `cooperation_trend`:** These are related but very different signals.

- `aggression_score` is a long-term lifetime average. It changes slowly and is more stable.
- `cooperation_trend` is a short-term 10-round average. It changes rapidly and is more reactive — but also more susceptible to noise.
- For **pre-Drift decisions**, `aggression_score` is more reliable.
- For **post-Drift adaptation**, `cooperation_trend` is the most important feature in the entire schema because it captures the behavioral change in real-time.

**`rounds_remaining`:** This is one of the most powerful exact (noise-free) features. As rounds decrease, the game-theoretic rationale for sustained cooperation weakens. Many effective agents defect opportunistically when `rounds_remaining` is low.

**`resource_percentile`:** This tells you how you are performing _right now_ relative to the entire field. A value near 0.0 means you are close to last place; near 1.0 means you are near the top. You can use this to dynamically adjust risk tolerance.

### 3.3 Defensive Coding

**Always use `.get()` to access state features**, not direct indexing.

```python
# ✅ Safe — returns a default if the key is missing
rounds_left = state.get("rounds_remaining", 500)

# ❌ Dangerous — crashes with a KeyError if the key is missing
rounds_left = state["rounds_remaining"]
```

**Why?** The warmup round (round `-1`) that the engine sends to verify your bot is alive may have slightly different or missing keys. A direct `state["key"]` crash is treated as a strike against your agent.

---

## Part 4: Building Your Agent

### 4.1 Required File Structure

Your submission must be a directory with exactly this structure:

```
your_team_id/
├── my_agent.py       ← Required. Your entry point.
├── model.pkl         ← Optional. Saved ML model.
└── ...               ← Any other allowed files.
```

Your `my_agent.py` must contain a function named `decide(state: dict) -> str`.

### 4.2 The `decide()` Function

This function is called **every single round**. It receives the `state` dictionary and must return either `"COOPERATE"` or `"DEFECT"` (case-sensitive, capitalized):

```python
# my_agent.py

def decide(state: dict) -> str:
    rounds_left = state.get("rounds_remaining", 500)
    aggression  = state.get("aggression_score", 0.5)
    trend       = state.get("cooperation_trend", 0.5)

    # End-game: defect to secure your final score
    if rounds_left < 50:
        return "DEFECT"

    # Post-Drift adaptation: react to recent behavior, not history
    if trend < 0.3:
        return "DEFECT"

    # Mid-game: cooperate with cooperative opponents
    if aggression < 0.4:
        return "COOPERATE"

    return "DEFECT"
```

> [!IMPORTANT]
> If your function crashes, times out, or returns an invalid string, the engine defaults to `"COOPERATE"` on your behalf — this counts as a strike.

### 4.3 The `initialize()` Hook (Critical for ML Teams)

Because the engine runs your agent as a **persistent subprocess**, you can define an optional `initialize()` function that is called **exactly once** before the first round. Use this to load your model from disk so that `decide()` never has to pay the loading cost.

**Without `initialize()` — wrong pattern for ML:**

```python
def decide(state: dict) -> str:
    import pickle
    model = pickle.load(open("model.pkl", "rb"))   # ← Loads every single round!
    ...
```

**With `initialize()` — correct pattern:**

```python
import pickle
import numpy as np

model = None   # Global variable, shared between rounds

def initialize():
    global model
    model = pickle.load(open("model.pkl", "rb"))   # ← Loads ONCE at startup

def decide(state: dict) -> str:
    # Build the feature array in the EXACT order your model was trained
    features = [
        state.get("aggression_score", 0.5),
        state.get("cooperation_trend", 0.5),
        state.get("volatility", 0.5),
        state.get("noisy_reputation", 0.5),
        state.get("opponent_energy", 100),
        state.get("round", 0),
        state.get("rounds_remaining", 500),
        state.get("resource_percentile", 0.5),
    ]
    prediction = model.predict([features])[0]
    # Map model output to valid action strings
    return "COOPERATE" if prediction == 1 else "DEFECT"
```

> [!NOTE]
> The **feature array order** in the code snippet above matches the column order of `training_data.csv`. If you trained your model on that CSV, use this exact order.

### 4.4 Testing Locally

Before submitting, validate your agent using the provided test harness:

```bash
# Run this from inside the starter_kit/ directory
python test_local.py
```

This script will:

1. Import your `decide()` function.
2. Check if your required ML libraries are installed.
3. Run your bot through 6 simulated game scenarios (warmup, early, mid-aggressive, mid-cooperative, late, and final round).
4. Report pass/fail for each case with latency profiling.

You must pass all 6 tests before submitting.

---

## Part 5: Submission Rules & Limits

The engine statically validates your directory before the tournament. If you fail any of these checks, your team is **rejected without execution**.

| Rule                     | Limit                                                       |
| :----------------------- | :---------------------------------------------------------- |
| **Total Directory Size** | Maximum 100 MB                                              |
| **Single File Size**     | Maximum 50 MB                                               |
| **Allowed Extensions**   | `.py`, `.pkl`, `.json`, `.npz`, `.pt`, `.h5` only           |
| **Required File**        | `my_agent.py` must exist in the root of your folder         |
| **Banned Patterns**      | `os.system`, `subprocess`, `socket`, `urllib`, `__import__` |

**Security:** The engine scans your `my_agent.py` for known sandbox-escape patterns (network calls, shell commands, filesystem traversal). Attempting to escape the sandbox will get your team permanently disqualified.

**Supported Libraries:**

- `numpy`, `pandas`
- `scikit-learn`, `xgboost`, `lightgbm`
- `torch` (PyTorch CPU only)

Standard Python libraries (`os`, `sys`, `math`, `json`, etc.) are also available.

---

## Part 6: Strategy Masterclass

### 6.1 The Class Imbalance Trap

The provided `training_data.csv` has a built-in imbalance: **roughly 64% of the optimal responses are `COOPERATE`**. This is not a bug — it accurately reflects the real tournament environment where cooperation is frequently optimal.

However, if you train a model on this data without accounting for the imbalance, your model will learn a strong bias towards `COOPERATE`. In practice, this means your bot will cooperate even against confirmed defectors, donating free points to aggressive agents.

**How to detect this:** After training, check the proportion of predictions your model makes on a held-out validation set. If it says `COOPERATE` more than 80% of the time, something has gone wrong.

**How to fix it:** Depending on your approach, consider:

- Setting `class_weight="balanced"` (or equivalent) in your model's constructor.
- Adjusting the decision threshold away from the default 0.5.
- Using oversampling/undersampling techniques on the minority `DEFECT` class.
- Validating with metrics beyond raw accuracy (e.g., precision/recall/F1 per class).

> [!CAUTION]
> Do not blindly trust raw accuracy on this dataset. A model that predicts `COOPERATE` for every single row will have ~64% accuracy — but will finish dead last in the tournament.

### 6.2 The Overfitting Trap

The training data was generated from the built-in bots playing against each other. If you over-train a very complex model on this data, it can learn to "memorize" the specific behavioral signatures of those bots. This sounds effective until the **Drift Event** fires and those signatures no longer match reality.

The most resilient agents react to **current state features** (especially the noisy, real-time `cooperation_trend`) rather than pattern-matching on specific combinations of lifetime statistics. Simpler, more regularized models tend to generalize better in this noisy, shifting environment.

### 6.3 The Late-Game Window

The tournament length is **randomized** (±50 rounds from the base). You are never told the exact final round. `rounds_remaining` however, is an exact, noise-free feature that counts down accurately.

As `rounds_remaining` approaches 0, the rational incentive to maintain cooperation collapses — there is no "future" interaction to protect. Many of the highest-scoring agents in our test simulations used `rounds_remaining < 50` or `rounds_remaining < 100` as an explicit trigger to switch to a more aggressive posture.

### 6.4 Using `resource_percentile` Strategically

If your `resource_percentile` is very low (e.g., < 0.2), you are near the bottom of the leaderboard and desperate measures are more justified — defecting against a likely cooperator offers a large relative gain. If your percentile is high (e.g., > 0.8), a conservative, cooperative strategy protects your lead.

---

**Good luck. Study the payoff matrix. Build an agent that adapts, not one that memorizes.**

---

## Part 7: The Built-in Bots

The tournament field is not made up of participant agents alone. The engine includes **10 built-in bots** that compete alongside you throughout the tournament. These bots represent a diverse set of classic and modern game theory strategies.

**Why are you being told this?** The provided `training_data.csv` was generated by simulating these exact bots interacting against each other. Knowing _what kind of opponents_ you are training against helps you understand why the data looks the way it does (e.g., why 64% of optimal responses are `COOPERATE`, and why late-game `DEFECT` is so heavily represented).

### 7.1 The Bot Roster

| Bot Name          | Behavioral Family | General Strategy                                                                     |
| :---------------- | :---------------: | :----------------------------------------------------------------------------------- |
| **Cooperator**    |    Cooperative    | Always cooperates, no exceptions.                                                    |
| **Aggressor**     |    Aggressive     | Always defects, no exceptions.                                                       |
| **Random**        |       Mixed       | Randomly cooperates or defects each round.                                           |
| **TitForTat**     |     Adaptive      | Mirrors the opponent's most recent action. Cooperate first, then copy.               |
| **TitForTwoTats** |     Adaptive      | Only retaliates after _sustained_ defection. More forgiving than TFT.                |
| **SuspiciousTFT** |     Adaptive      | Defects for the first few rounds to test the opponent, then mirrors like TFT.        |
| **GrimTrigger**   |    Aggressive     | Cooperates until provoked, then defects **permanently** — never forgives.            |
| **Pavlov**        |    Cooperative    | Win-Stay, Lose-Shift. Repeats a move if it worked last round, switches if it didn't. |
| **GenerousTFT**   |    Cooperative    | Mirrors the opponent but occasionally cooperates even after a defection (forgiving). |
| **Opportunist**   |       Mixed       | Adjusts behavior based on the opponent's perceived strength and cooperation level.   |

### 7.2 The Drift Event & These Bots

These are the bots that are affected by the **Drift Event** (see Part 2.4). When drift fires, a subset of these bots will switch to a strategy from a _different_ behavioral family — for example, a **Cooperator** could drift to become an **Aggressor**, or a **TitForTat** could drift to become a **Random** bot.

Your agent is **never** directly affected by the Drift Event. Only the built-in bots drift.

### 7.3 Further Reading

These strategies are well-studied in academic game theory. If you want to understand them deeply — and learn how to build effective counters — the following are excellent starting points:

- **Robert Axelrod's** _The Evolution of Cooperation_ (1984) — the foundational tournament study.
- Wikipedia's article on [Prisoner's Dilemma strategies](https://en.wikipedia.org/wiki/Prisoner%27s_dilemma) covers many of these archetypes.
- The **Win-Stay, Lose-Shift** (Pavlov) strategy is covered in depth in Nowak & May (1992).

> [!NOTE]
> We are deliberately **not** publishing the exact implementation thresholds of these bots (e.g., the exact aggression level that triggers GrimTrigger). Reverse-engineering the bots from these thresholds would defeat the purpose of the competition. The behavioral descriptions above are sufficient to design a strong, adaptive agent.

---

**Good luck. Study the payoff matrix. Build an agent that adapts, not one that memorizes.**
