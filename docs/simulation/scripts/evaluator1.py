import h2o
import pandas as pd
from h2o.automl import H2OAutoML

# -----------------------------
# 1. Start H2O
# -----------------------------
h2o.init()

# -----------------------------
# 2. Load and Prepare Data
# -----------------------------
df = pd.read_json("D:/Agent Engine For TechWeek/starter_kit/training_data.json")

# Flatten feature column
X = pd.json_normalize(df["features"])
y = df["opponent_type"]

data = X.copy()
data["target"] = y

# Convert to H2OFrame
hf = h2o.H2OFrame(data)

# Set target as categorical
hf["target"] = hf["target"].asfactor()

# -----------------------------
# 3. Train/Test Split
# -----------------------------
train, test = hf.split_frame(ratios=[0.8], seed=42)

x = [col for col in hf.columns if col != "target"]
y = "target"

# -----------------------------
# 4. Run AutoML
# -----------------------------
aml = H2OAutoML(
    max_runtime_secs=300,   # 5 minutes (good balance)
    seed=42,
    sort_metric="accuracy"
)

aml.train(x=x, y=y, training_frame=train)

# -----------------------------
# 5. Leaderboard (ALL MODELS)
# -----------------------------
lb = aml.leaderboard
print(lb)

# -----------------------------
# 6. Best Model Performance
# -----------------------------
leader = aml.leader
perf = leader.model_performance(test)

print(lb.head(rows=10))

# -----------------------------
# 7. Optional: Confusion Matrix
# -----------------------------
print(perf.confusion_matrix())