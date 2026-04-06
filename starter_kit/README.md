# Trust Fall — Agent Starter Kit

Welcome! This is your starting point for building an agent for the Trust Fall tournament.

Your goal is simple: write a function that decides whether to **COOPERATE**, **DEFECT**, or **IGNORE** based on the given state.

---

## 🚀 Quick Start

1. Open `my_agent.py`
2. Edit the `decide(state)` function
3. Run the local test harness
4. Submit your folder

---

## 🧩 Your Task

You must implement:

```python
def decide(state: dict) -> str:
    return "COOPERATE"  # or "DEFECT" or "IGNORE"
```

That's it. Every round, your function receives a `state` and must return one action.

---

## 📥 Input: `state`

You will receive a dictionary with information about the current situation.

Example:

```python
{
    "round": 42,
    "max_rounds": 500,
    "my_energy": 1200.0,
    "opponent_energy": 1100.0,
    "aggression_score": 0.7,
    "cooperation_trend": 0.4,
    "volatility": 0.6,
    "noisy_reputation": 0.5
}
```

Values may be noisy or imperfect — your job is to make good decisions anyway.

---

## 📤 Output

Your function must return exactly one of:

* `"COOPERATE"`
* `"DEFECT"`
* `"IGNORE"`

Anything else may be treated as invalid.

---

## 🧪 Testing Your Agent

Use the provided test tools to check your agent locally.

Example:

```bash
python test_harness.py
```

This lets you:

* run your agent against baseline bots
* debug behavior
* verify your code runs correctly

---

## ⚡ Tips

* Keep your agent fast — slow agents may struggle during evaluation
* Avoid loading models repeatedly inside `decide()`
* Start simple, then improve
* Test often

---

## 📦 Submission

Submit your folder containing:

```text
my_agent.py
(optional) model files
```

Do not include unnecessary files.

---

## 📘 Full Rules & Constraints

For complete details on constraints, environment, and allowed libraries, refer to:

👉 **Participant Guide**

---

## 🧠 Final Advice

Simple, efficient agents often outperform overly complex ones.

Focus on:

* making good decisions
* handling uncertainty
* staying consistent

Good luck — and have fun.
