import json
import os

LOG_DIR = r"c:\Users\parth\Documents\prisoners_dilemma\logs"
TS = "20260416_115057"

# Load all 3 leaderboards + master
def load_csv(path):
    rows = []
    with open(path) as f:
        lines = f.readlines()
    headers = lines[0].strip().split(",")
    for line in lines[1:]:
        if line.strip():
            vals = line.strip().split(",", len(headers)-1)
            rows.append(dict(zip(headers, vals)))
    return rows

run1 = load_csv(os.path.join(LOG_DIR, f"leaderboard_{TS}.csv"))
run2 = load_csv(os.path.join(LOG_DIR, f"leaderboard_{TS}_run2.csv"))
run3 = load_csv(os.path.join(LOG_DIR, f"leaderboard_{TS}_run3.csv"))

with open(os.path.join(LOG_DIR, f"master_summary_{TS}.json")) as f:
    master = json.load(f)

print("=" * 70)
print("RUN 1 LEADERBOARD")
print("=" * 70)
print(f"{'Rank':<5} {'Agent':<45} {'Score':>6} {'Elo':>8} {'Bot':>5}")
print("-" * 70)
for i, r in enumerate(run1, 1):
    bot = "YES" if r["is_bot"] == "True" else ""
    print(f"{i:<5} {r['agent_id']:<45} {r['score']:>6} {float(r['elo']):>8.1f} {bot:>5}")

print("\n" + "=" * 70)
print("RUN 2 LEADERBOARD")
print("=" * 70)
print(f"{'Rank':<5} {'Agent':<45} {'Score':>6} {'Elo':>8} {'Bot':>5}")
print("-" * 70)
for i, r in enumerate(run2, 1):
    bot = "YES" if r["is_bot"] == "True" else ""
    print(f"{i:<5} {r['agent_id']:<45} {r['score']:>6} {float(r['elo']):>8.1f} {bot:>5}")

print("\n" + "=" * 70)
print("RUN 3 LEADERBOARD")
print("=" * 70)
print(f"{'Rank':<5} {'Agent':<45} {'Score':>6} {'Elo':>8} {'Bot':>5}")
print("-" * 70)
for i, r in enumerate(run3, 1):
    bot = "YES" if r["is_bot"] == "True" else ""
    print(f"{i:<5} {r['agent_id']:<45} {r['score']:>6} {float(r['elo']):>8.1f} {bot:>5}")

print("\n" + "=" * 70)
print("MASTER AVERAGE LEADERBOARD (3 Runs)")
print("=" * 70)
rankings = master["rankings"]
print(f"{'Rank':<5} {'Agent':<45} {'Avg Score':>10} {'Avg Elo':>9} {'Bot':>5}")
print("-" * 70)
for i, r in enumerate(rankings, 1):
    bot = "YES" if r.get("is_bot") else ""
    print(f"{i:<5} {r['agent_id']:<45} {r['score']:>10.1f} {r['elo']:>9.1f} {bot:>5}")

# Cross-run score variance
print("\n" + "=" * 70)
print("RANK STABILITY ANALYSIS (Participants only)")
print("=" * 70)

def score_map(rows):
    return {r["agent_id"]: int(r["score"]) for r in rows}

s1 = score_map(run1)
s2 = score_map(run2)
s3 = score_map(run3)

bot_ids = {r["agent_id"] for r in rankings if r.get("is_bot")}
all_agents = set(s1) | set(s2) | set(s3)
part_ids = [a for a in all_agents if a not in bot_ids]

print(f"{'Agent':<45} {'R1':>6} {'R2':>6} {'R3':>6} {'Avg':>7} {'Swing':>7}")
print("-" * 80)

variance_data = []
for a in part_ids:
    scores = [s1.get(a, 0), s2.get(a, 0), s3.get(a, 0)]
    avg = sum(scores) / 3
    swing = max(scores) - min(scores)
    variance_data.append((a, scores, avg, swing))

variance_data.sort(key=lambda x: x[2], reverse=True)
for a, scores, avg, swing in variance_data:
    flag = " <-- UNSTABLE" if swing > 300 else ""
    print(f"{a:<45} {scores[0]:>6} {scores[1]:>6} {scores[2]:>6} {avg:>7.0f} {swing:>7}{flag}")

print("\nSwing = max score - min score across 3 runs")
