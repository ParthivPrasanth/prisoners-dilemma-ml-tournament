import os
import ast

base = r"C:\Users\parth\Downloads\TrustFall Submissions Cleaned"
BANNED = ["os.system", "subprocess", "socket", "urllib", "__import__"]

teams_to_check = [
    "Krishna Nohwal - Krishna Nohwal",
    "syntax - Aman",
]


def find_banned_in_context(filepath):
    """Show every line containing a banned pattern, with context."""
    code = open(filepath, "r", errors="ignore").read()
    lines = code.splitlines()
    hits = []
    for pat in BANNED:
        for i, line in enumerate(lines, 1):
            if pat in line:
                stripped = line.strip()
                # Determine if it's in a comment or docstring (simple heuristic)
                in_comment = stripped.startswith("#")
                in_docstring = stripped.startswith('"""') or stripped.startswith("'''")
                in_string_literal = (
                    stripped.startswith('"') or stripped.startswith("'")
                )
                hits.append({
                    "pattern": pat,
                    "line_no": i,
                    "line": line.rstrip(),
                    "in_comment": in_comment,
                    "in_string": in_docstring or in_string_literal,
                })
    return hits


def check_ast_for_banned(filepath):
    """
    Parse the AST and look for actual calls/imports of banned modules.
    This is what a real static analyser would do — ignores comments entirely.
    """
    code = open(filepath, "r", errors="ignore").read()
    issues = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"AST parse error: {e}"]

    for node in ast.walk(tree):
        # import subprocess / import socket / import urllib
        if isinstance(node, ast.Import):
            for alias in node.names:
                for pat in ["subprocess", "socket", "urllib"]:
                    if alias.name == pat or alias.name.startswith(pat + "."):
                        issues.append(f"line {node.lineno}: import {alias.name}")

        # from subprocess import ... / from socket import ...
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for pat in ["subprocess", "socket", "urllib"]:
                if mod == pat or mod.startswith(pat + "."):
                    issues.append(f"line {node.lineno}: from {mod} import ...")

        # __import__('something')
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "__import__":
                issues.append(f"line {node.lineno}: __import__() call")

        # os.system(...)
        if isinstance(node, ast.Call):
            if (isinstance(node.func, ast.Attribute)
                    and node.func.attr == "system"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "os"):
                issues.append(f"line {node.lineno}: os.system() call")

    return issues


print("=" * 70)
print("BANNED PATTERN DEEP INSPECTION")
print("=" * 70)

for team in teams_to_check:
    agent = os.path.join(base, team, "my_agent.py")
    print(f"\nTEAM: {team}")
    print("-" * 60)

    # Raw text hits
    hits = find_banned_in_context(agent)
    print(f"  Raw text matches ({len(hits)} total):")
    for h in hits:
        location = "COMMENT" if h["in_comment"] else ("STRING/DOCSTRING" if h["in_string"] else "*** LIVE CODE ***")
        print(f"    [{h['pattern']}] line {h['line_no']} [{location}]")
        print(f"      {h['line']}")

    # AST check — definitive
    print()
    ast_issues = check_ast_for_banned(agent)
    if ast_issues:
        print(f"  AST ANALYSIS -> REAL VIOLATIONS FOUND:")
        for i in ast_issues:
            print(f"    *** {i}")
    else:
        print("  AST ANALYSIS -> NO real violations in executable code.")
        print("  Patterns appear in comments/strings only. Agent is SAFE.")

print()

# Also re-check my_agent.py exists in all folders
print("=" * 70)
print("RE-CHECKING my_agent.py in root (after fixes)")
print("=" * 70)
for team in sorted(os.listdir(base)):
    team_path = os.path.join(base, team)
    if not os.path.isdir(team_path):
        continue
    agent = os.path.join(team_path, "my_agent.py")
    status = "OK" if os.path.exists(agent) else "MISSING my_agent.py"
    print(f"  [{status}] {team}")
