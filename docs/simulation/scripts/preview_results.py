import json, glob, os
log = sorted(glob.glob('logs/summary_*.json'), key=os.path.getmtime, reverse=True)[0]
data = json.load(open(log))
agents = sorted(data['agents'], key=lambda a: a['final_score'], reverse=True)

print('=== TOP 15 FINAL LEADERBOARD ===')
print(f"{'Rank':<5} {'Agent':<35} {'Score':>6}  {'Elo':>7}  {'Coop%':>6}  {'Group':<12}")
print('-'*80)
for i, a in enumerate(agents[:15], 1):
    total = max(a['total_coops'] + a['total_defects'], 1)
    c = a['total_coops'] / total * 100
    grp = 'Bot' if a['is_bot'] else ('Heuristic' if a['agent_id'].startswith('team_H') else 'ML')
    print(f"{i:<5} {a['agent_id']:<35} {a['final_score']:>6}  {a['elo_rating']:>7.0f}  {c:>5.0f}%  {grp:<12}")

print()
print("-- Bottom 5 --")
for i, a in enumerate(agents[-5:], len(agents)-4):
    total = max(a['total_coops'] + a['total_defects'], 1)
    c = a['total_coops'] / total * 100
    grp = 'Bot' if a['is_bot'] else ('Heuristic' if a['agent_id'].startswith('team_H') else 'ML')
    print(f"{i:<5} {a['agent_id']:<35} {a['final_score']:>6}  {a['elo_rating']:>7.0f}  {c:>5.0f}%  {grp:<12}")

print()
print("DRIFT: round 222")
print(f"Total rounds played: {data['final_round']}")
