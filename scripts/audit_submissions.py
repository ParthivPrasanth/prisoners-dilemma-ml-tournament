import os
import pickle
import re

base = r"C:\Users\parth\Downloads\TrustFall Submissions Cleaned"

BANNED = ["os.system", "subprocess", "socket", "urllib", "__import__"]
ALLOWED_EXTS = {".py", ".pkl", ".json", ".npz", ".pt", ".h5"}
MAX_DIR_MB = 100
MAX_FILE_MB = 50

results = []

for team in sorted(os.listdir(base)):
    team_path = os.path.join(base, team)
    if not os.path.isdir(team_path):
        continue

    issues = []
    warnings = []
    info = []

    # 1. List all files (recursive)
    all_files = []
    for root, dirs, files in os.walk(team_path):
        for f in files:
            all_files.append(os.path.join(root, f))

    # 2. Check my_agent.py exists
    agent_path = os.path.join(team_path, "my_agent.py")
    has_agent = os.path.exists(agent_path)
    if not has_agent:
        issues.append("MISSING my_agent.py")

    # 3. File extensions
    for fp in all_files:
        ext = os.path.splitext(fp)[1].lower()
        fname = os.path.basename(fp)
        if fname == ".DS_Store":
            warnings.append("Junk file: .DS_Store (harmless)")
            continue
        if ext not in ALLOWED_EXTS:
            issues.append("Banned extension: " + fname)

    # 4. File sizes
    total_bytes = 0
    for fp in all_files:
        if os.path.basename(fp) == ".DS_Store":
            continue
        sz = os.path.getsize(fp)
        total_bytes += sz
        if sz > MAX_FILE_MB * 1024 * 1024:
            issues.append("File too large ({:.1f}MB): {}".format(sz / 1024 / 1024, os.path.basename(fp)))
    total_mb = total_bytes / 1024 / 1024
    if total_mb > MAX_DIR_MB:
        issues.append("Directory too large: {:.1f}MB".format(total_mb))
    else:
        info.append("Total size: {:.2f}MB".format(total_mb))

    # 5. Scan my_agent.py
    if has_agent:
        code = open(agent_path, "r", errors="ignore").read()

        # Banned patterns
        for pat in BANNED:
            if pat in code:
                issues.append("Banned pattern found: " + pat)

        # Has decide()
        if "def decide(" not in code:
            issues.append("No decide() function found")

        # Has initialize()
        if "def initialize(" in code:
            info.append("Has initialize()")
        else:
            warnings.append("No initialize() - fine if no model")

        # Check return values — look for bare `return <non-string>` near "COOPERATE"/"DEFECT" logic
        # Find all return statements
        bare_returns = re.findall(r"^\s*return\s+([^\"'\n]+)\s*$", code, re.MULTILINE)
        suspicious = []
        for r in bare_returns:
            r = r.strip()
            # skip common legitimate returns
            if r in ("None", "action", "_AGENT.decide(state)", "COOPERATE", "DEFECT"):
                continue
            if r.startswith("\"") or r.startswith("'"):
                continue
            if "COOPERATE" in r or "DEFECT" in r:
                continue
            if r == "prediction" or r == "pred":
                suspicious.append(r)
        if suspicious:
            warnings.append("Possible raw model return (no string mapping): " + str(suspicious))

    # 6. Model files
    model_files = [f for f in all_files if os.path.splitext(f)[1] in {".pkl", ".pt", ".h5", ".npz"}]
    if model_files:
        names = [os.path.basename(f) for f in model_files]
        info.append("Model files: " + str(names))

        # Inspect .pkl classes
        for mf in model_files:
            if not mf.endswith(".pkl"):
                continue
            try:
                with open(mf, "rb") as f:
                    obj = pickle.load(f)
                if hasattr(obj, "classes_"):
                    info.append("  {} classes_: {}".format(os.path.basename(mf), list(obj.classes_)))
                elif isinstance(obj, dict):
                    inner = obj.get("model", obj.get("pipe", None))
                    if inner is not None and hasattr(inner, "classes_"):
                        info.append("  {} (dict) classes_: {}".format(os.path.basename(mf), list(inner.classes_)))
                    else:
                        info.append("  {} is dict, keys: {}".format(os.path.basename(mf), list(obj.keys())[:6]))
            except Exception as e:
                warnings.append("Could not load {}: {}".format(os.path.basename(mf), str(e)[:60]))
    else:
        info.append("No model files (pure heuristic)")

    results.append((team, issues, warnings, info))

# ── Print report ────────────────────────────────────────────────────────────
print("=" * 70)
print("TRUST FALL — SUBMISSION AUDIT REPORT")
print("Total submissions: {}".format(len(results)))
print("=" * 70)

ok = [r for r in results if not r[1] and not r[2]]
warn = [r for r in results if not r[1] and r[2]]
fail = [r for r in results if r[1]]

print("\n[CLEAN - {}]".format(len(ok)))
for team, issues, warnings, info in ok:
    print("  OK  " + team)
    for n in info:
        print("       " + n)

print("\n[WARNINGS - {}]".format(len(warn)))
for team, issues, warnings, info in warn:
    print("  WARN  " + team)
    for w in warnings:
        print("       WARN: " + w)
    for n in info:
        print("       " + n)

print("\n[FAILED - {}]".format(len(fail)))
for team, issues, warnings, info in fail:
    print("  FAIL  " + team)
    for i in issues:
        print("       ISSUE: " + i)
    for w in warnings:
        print("       WARN: " + w)
    for n in info:
        print("       " + n)

print("\n" + "=" * 70)
print("Summary: {} OK, {} warnings, {} failed".format(len(ok), len(warn), len(fail)))
