"""
Trust Fall — Local Agent Tester
================================
Run this script to verify your my_agent.py works correctly
before submitting it to the tournament.

Usage:
    python test_local.py

It will:
  1. Import your decide() function
  2. Run dependency sanity checks
  3. Feed it a series of mock game states (20x per case)
  4. Verify stability, output validity, and latency
  5. Report pass/fail for each test case with profiling data
"""

import sys
import time
import importlib.util
import statistics

VALID_ACTIONS = {"COOPERATE", "DEFECT", "IGNORE"}
REPEAT_CALLS = 20  # Number of times to call decide() per test case

# Standard libraries with guaranteed availability
SUPPORTED_LIBRARIES = [
    "numpy",
    "pandas",
    "sklearn",
]

# ── Mock states that simulate different tournament scenarios ──
TEST_STATES = [
    {
        "name": "Early round — neutral opponent",
        "state": {
            "round": 5,
            "max_rounds": 500,
            "opponent_energy": 100,
            "my_energy": 100,
            "noisy_reputation": 0.5,
            "aggression_score": 0.5,
        },
    },
    {
        "name": "Mid game — aggressive opponent",
        "state": {
            "round": 250,
            "max_rounds": 500,
            "opponent_energy": 3500,
            "my_energy": 2100,
            "noisy_reputation": 0.2,
            "aggression_score": 0.85,
        },
    },
    {
        "name": "Late game — cooperative opponent",
        "state": {
            "round": 480,
            "max_rounds": 500,
            "opponent_energy": 4200,
            "my_energy": 4100,
            "noisy_reputation": 0.9,
            "aggression_score": 0.1,
        },
    },
    {
        "name": "Edge case — round 1",
        "state": {
            "round": 1,
            "max_rounds": 500,
            "opponent_energy": 0,
            "my_energy": 0,
            "noisy_reputation": 0.5,
            "aggression_score": 0.5,
        },
    },
    {
        "name": "Edge case — final round",
        "state": {
            "round": 500,
            "max_rounds": 500,
            "opponent_energy": 5000,
            "my_energy": 1000,
            "noisy_reputation": 0.0,
            "aggression_score": 1.0,
        },
    },
]


def load_agent():
    """Dynamically load my_agent.py from the current directory."""
    spec = importlib.util.spec_from_file_location("my_agent", "my_agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_dependencies():
    """Check which common ML libraries are available locally."""
    available = []
    missing = []

    for lib in SUPPORTED_LIBRARIES:
        try:
            __import__(lib)
            available.append(lib)
        except ImportError:
            missing.append(lib)

    return available, missing


def run_stability_test(agent, state, name, test_num):
    """
    Run decide() multiple times and collect latency statistics.
    Returns: (success, results, warnings) where warnings is a list of warning strings.
    """
    times = []
    results = []
    errors = []
    warnings = []

    for i in range(REPEAT_CALLS):
        start = time.perf_counter()
        try:
            result = agent.decide(state)
            elapsed = time.perf_counter() - start
            times.append(elapsed)
            results.append(result)
        except Exception as e:
            elapsed = time.perf_counter() - start
            times.append(elapsed)
            errors.append((i, str(e)))

    # Check for crashes
    if errors:
        return False, {
            "error": f"Crashed on calls: {[e[0] for e in errors]}",
            "details": errors[0][1],
        }, []

    # Check result consistency (all valid actions)
    invalid_results = [r for r in results if r not in VALID_ACTIONS]
    if invalid_results:
        return False, {
            "error": f"Invalid outputs detected",
            "details": f"Got {invalid_results[:3]}... (expected one of {VALID_ACTIONS})",
        }, []

    # Check result stability (warn if outputs vary wildly, but don't fail)
    unique_results = set(results)
    is_deterministic = len(unique_results) == 1

    # Timing statistics
    first_time = times[0]
    subsequent_times = times[1:]

    avg_time = statistics.mean(times) if times else 0
    max_time = max(times) if times else 0
    avg_subsequent = statistics.mean(subsequent_times) if subsequent_times else 0

    # Cold-start detection: first call significantly slower than average
    cold_start_ratio = first_time / avg_subsequent if avg_subsequent > 0 else 1.0
    has_cold_start = cold_start_ratio > 2.0 and first_time > 0.5

    # Check for degradation (increasing latency over calls)
    has_degradation = False
    if len(times) >= 10:
        first_half = statistics.mean(times[:len(times)//2])
        second_half = statistics.mean(times[len(times)//2:])
        if second_half > first_half * 1.5 and second_half - first_half > 0.1:
            has_degradation = True
            warnings.append("Latency increased over repeated calls")

    # Check soft timeout (warn if exceeds 3.0s, but don't fail)
    if max_time > 3.0:
        warnings.append(f"High latency detected ({format_time(max_time)} ms)")

    return True, {
        "times": times,
        "avg_time": avg_time,
        "max_time": max_time,
        "first_time": first_time,
        "cold_start_ratio": cold_start_ratio,
        "has_cold_start": has_cold_start,
        "is_deterministic": is_deterministic,
        "unique_results": unique_results,
        "has_degradation": has_degradation,
        "warnings": warnings,
    }, warnings


def format_time(t):
    """Format time in ms with 2 decimal places."""
    return f"{t*1000:.2f}"


def main():
    print("=" * 60)
    print("  Trust Fall — Local Agent Tester")
    print("=" * 60)
    print()

    try:
        agent = load_agent()
    except ImportError as e:
        print(f"[WARN] Import error during agent loading: {e}")
        print("       (Tournament environment may have different libraries available)")
        print()
        sys.exit(1)
    except FileNotFoundError:
        print("[FAIL] Could not find my_agent.py in the current directory.")
        print("       Make sure you run this script from inside your submission folder.")
        sys.exit(1)
    except Exception as e:
        print(f"[FAIL] Error loading my_agent.py: {e}")
        sys.exit(1)

    if not hasattr(agent, "decide"):
        print("[FAIL] my_agent.py does not define a decide() function.")
        sys.exit(1)

    print("[OK] Agent loaded successfully.")

    # Generic guidance for model loading
    print("[INFO] For better performance, load models/data at module level")
    print("       rather than inside decide() to avoid per-call overhead.")

    print()

    # ── Run Test Cases ──
    passed = 0
    failed = 0
    total_warnings = 0

    for i, test in enumerate(TEST_STATES, 1):
        name = test["name"]
        state = test["state"]

        success, results, warnings = run_stability_test(agent, state, name, i)

        if not success:
            print(f"  [{i}] FAIL  {name}")
            print(f"             Error: {results['error']}")
            print(f"             {results['details']}")
            failed += 1
            continue

        # Success — print summary with profiling data
        status = "PASS"
        warning_mark = ""
        if warnings:
            warning_mark = " ⚠"
            total_warnings += len(warnings)

        determinism_note = ""
        if not results["is_deterministic"]:
            determinism_note = " (non-deterministic: multiple valid outputs seen)"

        print(f"  [{i}] {status}  {name}{warning_mark}")
        print(f"             Latency: avg={format_time(results['avg_time'])} ms, max={format_time(results['max_time'])} ms{determinism_note}")

        for warning in warnings:
            print(f"             Note: {warning}")

        passed += 1

    # ── Summary ──
    print()
    print("-" * 60)
    total = passed + failed
    if failed == 0:
        print(f"  Result: ALL {total} TESTS PASSED")
        if total_warnings > 0:
            print(f"  Note: {total_warnings} warning(s) found — review performance notes above.")
    else:
        print(f"  Result: {passed}/{total} passed, {failed} failed")
        print("  Fix the issues above before submitting.")
    print("-" * 60)


if __name__ == "__main__":
    main()
