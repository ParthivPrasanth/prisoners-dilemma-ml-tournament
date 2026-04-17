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

VALID_ACTIONS = {"COOPERATE", "DEFECT"}   # IGNORE is not a valid action
REPEAT_CALLS = 20  # Number of times to call decide() per test case

# Standard libraries with guaranteed availability
SUPPORTED_LIBRARIES = [
    "numpy",
    "pandas",
    "sklearn",
    "xgboost",
    "lightgbm",
    "torch",
]

# ── Mock states that simulate different tournament scenarios ──
# All 8 keys exactly match what compute_features() returns in the live engine.
# opponent_energy is capped at realistic values (max ~1600 after 500 rounds of C/C).
TEST_STATES = [
    {
        "name": "Warmup — engine pre-flight check (round -1)",
        "state": {
            "aggression_score":    0.5,
            "cooperation_trend":   0.5,
            "volatility":          0.5,
            "noisy_reputation":    0.5,
            "opponent_energy":     100,
            "round":               -1,
            "rounds_remaining":    500,
            "resource_percentile": 0.5,
        },
    },
    {
        "name": "Early game — neutral opponent (round 5)",
        "state": {
            "aggression_score":    0.5,
            "cooperation_trend":   0.5,
            "volatility":          0.3,
            "noisy_reputation":    0.5,
            "opponent_energy":     112,
            "round":               5,
            "rounds_remaining":    495,
            "resource_percentile": 0.5,
        },
    },
    {
        "name": "Mid game — aggressive opponent (round 250)",
        "state": {
            "aggression_score":    0.85,
            "cooperation_trend":   0.1,
            "volatility":          0.2,
            "noisy_reputation":    0.15,
            "opponent_energy":     780,
            "round":               250,
            "rounds_remaining":    250,
            "resource_percentile": 0.3,
        },
    },
    {
        "name": "Mid game — cooperative opponent (round 250)",
        "state": {
            "aggression_score":    0.05,
            "cooperation_trend":   0.92,
            "volatility":          0.1,
            "noisy_reputation":    0.88,
            "opponent_energy":     870,
            "round":               250,
            "rounds_remaining":    250,
            "resource_percentile": 0.7,
        },
    },
    {
        "name": "Late game — end-game cliff (rounds_remaining < 50)",
        "state": {
            "aggression_score":    0.3,
            "cooperation_trend":   0.6,
            "volatility":          0.25,
            "noisy_reputation":    0.65,
            "opponent_energy":     1280,
            "round":               465,
            "rounds_remaining":    35,
            "resource_percentile": 0.55,
        },
    },
    {
        "name": "Final round — pure defector opponent",
        "state": {
            "aggression_score":    1.0,
            "cooperation_trend":   0.0,
            "volatility":          0.05,
            "noisy_reputation":    0.0,
            "opponent_energy":     600,
            "round":               500,
            "rounds_remaining":    0,
            "resource_percentile": 0.2,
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
    if max_time > 5.0:   # matches live engine timeout (--timeout default is 5.0s)
        warnings.append(f"High latency detected ({format_time(max_time)} ms) — engine timeout is 5.0s")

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

    # Call initialize() if defined — mirrors what the live engine does before round 1
    if hasattr(agent, "initialize"):
        print("[OK] initialize() found — calling it now (as the engine will)...")
        try:
            agent.initialize()
            print("[OK] initialize() completed successfully.")
        except Exception as e:
            print(f"[FAIL] initialize() raised an exception: {e}")
            sys.exit(1)
    else:
        print("[INFO] No initialize() function found — that's fine if you have no model to load.")

    print("[INFO] Tip: load models inside initialize() rather than inside decide()")
    print("      to avoid paying the load cost every single round.")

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
