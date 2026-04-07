import json
import pandas as pd

rows = []

with open("D:/Agent Engine For TechWeek/starter_kit/training_data_clean.json", "r") as f:
    data = json.load(f)

for entry in data:
    features = entry["features"]

    row = {
        "aggression_score": features["aggression_score"],
        "cooperation_trend": features["cooperation_trend"],
        "volatility": features["volatility"],
        "noisy_reputation": features["noisy_reputation"],
        "opponent_energy": features["opponent_energy"],
        "round": features["round"],
        "tournament_phase": features["tournament_phase"],
        "resource_percentile": features["resource_percentile"],
        "target": entry["optimal_response"]
    }

    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv("train.csv", index=False)

print("Rows:", len(df))
print("CSV saved successfully")
