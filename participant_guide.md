# Trust Fall: Official Bot Creation Guidelines & Constraints

Welcome to the Trust Fall Iterated Prisoner's Dilemma tournament! To ensure a highly performant, fully fair, and seamless competitive event, all agent submissions are processed by a robust sandbox engine. 

Whether you are writing a simple logic bot or a heavyweight Deep Learning model, your submission **must comply with the following constraints**. Submissions failing these rules will either be automatically rejected or reliably crash during execution.

---

## 1. Submission Structure & Interface
Your submission must be a single directory containing exactly one mandatory entry point: `my_agent.py`.

### The `decide` Function
Your `my_agent.py` must contain a function named `decide` that takes exactly one dictionary argument (`state`) and perfectly returns one of three strings: `"COOPERATE"`, `"DEFECT"`, or `"IGNORE"`.

```python
# my_agent.py
def decide(state: dict) -> str:
    # Your logic here
    return "COOPERATE"
```

---

## 2. Machine Learning & Deep Learning Loading
Because ML/DL models (e.g., PyTorch, scikit-learn) are often heavy, tournament runners execute agents **persistently**. However, strict statelessness is enforced.

### The `initialize()` Hook (Optional but Highly Recommended for ML)
If your bot relies on an ML model, you should load it **once** globally rather than reloading the file on every interaction, to avoid timing out. If your `my_agent.py` contains a function named `initialize()`, the engine ensures it is executed exactly once during startup context.

```python
# my_agent.py
import pickle
model = None

def initialize():
    global model
    with open("my_model.pkl", "rb") as f:
        model = pickle.load(f)

def decide(state: dict) -> str:
    # model is ready instantly without reloading!
    prediction = model.predict(...)
```

---

## 3. Storage & Sizing Limits
The engine statically verifies your agent against physical limits before running. If you exceed these, your submission is **immediately rejected without execution**:
* **Maximum Submission Directory Size:** 100 MB total.
* **Maximum Single File Size:** 50 MB limits.
* **Allowed File Types:** You may only submit the following file extensions alongside your scripts: `.py`, `.pkl`, `.json`, `.npz`, `.pt`, `.h5`. (Non-standard shells, binaries, and zips will result in total rejection).

---

## 4. Hardware & Performance Constraints
All interacting bots are securely locked within sandbox processes scaling over hundreds of matches per second.

* **No GPU Access & Multi-Threading Limit:** To ensure hardware parity across all participants, **all AI operates exclusively on CPU** (`CUDA_VISIBLE_DEVICES="-1"`). Multi-threading extensions inside frameworks like PyTorch and Numpy are strictly suppressed (`OMP_NUM_THREADS="1"`).
* **Maximum Ram Overhead:** 512 Megabytes per process. Exceeding `512MB RAM` triggers the psutil watchdog which abruptly snipes your agent.
* **Timeouts & Strikes:** You have exactly **7.0 seconds maximum** to return a move. If you time out, you receive a strike. After **5 strikes**, your agent is perma-banned and automatically defaults to `"COOPERATE"` for the entire remainder of the tournament.

> **Note on Model Size:** Given the CPU-only limit, 7-second timeouts, and 512MB RAM ceiling, small to medium models (~10-40MB weights, e.g., ensemble trees, linear predictors, or very small MLPs) will run comfortably. Large deep transformer models are highly likely to exceed memory/latency budgets and perma-crash.

---

## 5. Statelessness & Tracking Restrictions

A core principle of Trust Fall is anonymity and fair-play constraints. Opponent manipulation exploits are mechanically disabled.

1. **No Opponent Identifiers:** The engine never tells you who you are playing to prevent matchmaking tracking and targeted meta-games against specific players.
2. **Context Annihilation:** While the overall process does persist (to keep your heavy ML module weights active in RAM), your `decide()` call is wrapped in a dynamic execution scope. Any global variables, caches, or state arrays you attempt to artificially populate inside `decide()` to "remember" previous games will be continuously garbage-collected into the void the moment your call ends!
3. **Reset Cycle:** For safety, the entire persistent shell resets every 50 matches natively.

### The Input State
Instead of cheating with memory, you are natively provided the total interaction context during your exact current match by the `state` dictionary parameter!

```json
{
    "round": 142,
    "max_rounds": 500,
    "opponent_energy": 2860.0,
    "my_energy": 3120.0,
    "noisy_reputation": 0.45,
    "aggression_score": 0.62,
    "match_history": [
        {"mine": "COOPERATE", "opponent": "DEFECT"},
        {"mine": "DEFECT", "opponent": "DEFECT"}
    ]
}
```
*(Your algorithm must purely interpret this state each round.)*

---

## 6. Official Library Tier Support
You may rely on python standard libraries. Additionally, the host server fully supports the following tier of data science frameworks. Attempting imports outside this set risks `ImportError` crashes.

**Data & Analytics Tier:**
* `numpy`
* `pandas`

**ML Tier:**
* `scikit-learn`
* `xgboost` 
* `lightgbm`

**DL Tier (Host Specific):**
* `torch` (PyTorch CPU - check with host organizers if explicitly activated)

---

## 7. Disallowed System Actions & Security
The sandbox engine performs aggressive string heuristic pattern-matching onto python files to catch malicious behavior. Attempting network calls (which are blocked), escaping Python introspection bounds (`__builtins__`), launching shell subprocesses (`os.system`, `subprocess`), or crawling filesystem trees upward (`..//`) will get the submission permanently sidelined manually by the warm-up validator.
