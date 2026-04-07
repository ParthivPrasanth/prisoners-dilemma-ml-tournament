import json

# -----------------------------
# CONFIG: Set file paths
# -----------------------------
INPUT_PATH = "D:/Agent Engine For TechWeek/starter_kit/training_data.json"
OUTPUT_PATH = "D:/Agent Engine For TechWeek/starter_kit/training_data_clean.json"

# -----------------------------
# Load dataset
# -----------------------------
with open(INPUT_PATH, "r") as f:
    data = json.load(f)

print("Before cleaning (first record):")
print(data[0])

# -----------------------------
# Remove leakage field
# -----------------------------
for record in data:
    if "opponent_next_action" in record:
        del record["opponent_next_action"]

print("\nAfter cleaning (first record):")
print(data[0])

# -----------------------------
# Save cleaned dataset
# -----------------------------
with open(OUTPUT_PATH, "w") as f:
    json.dump(data, f, indent=2)

# -----------------------------
# Confirmation
# -----------------------------
print("Leakage column removed successfully.")
print(f"Cleaned dataset saved at: {OUTPUT_PATH}")
