# Prisoner's Dilemma Agent Engine — IEEE TechWeek

Welcome to the central repository for the IEEE TechWeek Prisoner's Dilemma Tournament. 

This repository houses the execution engine, the sandbox runner, and the web interface used to host the live competitive event. Participants submit autonomous agents (either heuristics or machine learning models) that battle each other in iterative rounds of the Prisoner's Dilemma to secure the highest resource score.

## 🏆 The Core Mechanic: The Payoff Matrix

At the heart of the engine is the classic Prisoner's Dilemma payoff matrix. Your agent's sole ability is to return either `"COOPERATE"` or `"DEFECT"` each round. The engine compares your action with your anonymous opponent's action to grant resource points:

| Your Action | Opponent's Action | Your Gain | Opponent's Gain |
|:---:|:---:|:---:|:---:|
| **COOPERATE** | **COOPERATE** | +3 | +3 |
| **COOPERATE** | **DEFECT** | 0 | +5 |
| **DEFECT** | **COOPERATE** | +5 | 0 |
| **DEFECT** | **DEFECT** | +1 | +1 |

*Note: The goal is to maximize your total accumulated points by the end of the tournament. The tournament does not measure win/loss ratios; only total score determines the winner.*

---

## 📖 For Participants: Where to Start

If you are a competitor looking to build an agent, **start with the official rulebook**:
👉 **[Read the Participant Guide (`participant_guide.md`)!](starter_kit/participant_guide.md)**

Once you've read the rules and constraints, head over to the `starter_kit/` directory to find:
- The `my_agent.py` template file
- The `training_data.csv` to train your models
- The `test_local.py` validation script

---

## ⚙️ For Organizers: Engine Management

The engine is written in native Python and utilizes a headless Flask server to push real-time updates.

### Setup
```bash
pip install -r requirements.txt
```

### Running the Tournament
Place all participant folders into the `submissions/` directory, then start the engine:

```bash
python main.py --rounds 500 --agents-dir submissions
```

### Advanced Engine Configurations
The `main.py` entry point supports several configurations for professional deployments:
- `--runs X`: Run multiple consecutive simulations and average the scores.
- `--timeout X.X`: Force-kill threshold for slow agents (default 5.0 seconds).
- `--no-drift`: Disable the mid-game personality mixing event for a completely static baseline tournament.

Once running, navigate to `http://localhost:5000` to view the live dashboard and real-time Elo tracking.

---

## 📁 Repository Structure
- `bots/` → The internal suite of built-in archetype bots.
- `core/` → Engine mechanics, Game Theory resolution, and the Drift Event system.
- `docs/` → Advanced tournament simulation analyses and the Changelog.
- `sandbox/` → Subprocess isolation logic, directory validation, and memory monitoring.
- `server/` → Live API and static dashboard presentation.
- `starter_kit/` → Resources provided to the competing teams.
- `submissions/` → The staging ground for participant codes.
