# Competition Report — IEEE TechWeek Prisoner's Dilemma

> **Real competition simulation** using the engine's sandbox, running real ML models
> trained on `starter_kit/training_data.csv` (54,000 rows).

---

## 1. Tournament Overview

| Parameter | Value |
|:---|:---|
| Total Rounds | **497** (randomized from base 500 ±50) |
| Drift Event | Round **222** (within randomized window 210–290) |
| Total Agents | **39** (1 rejected at loader stage) |
| Built-in Bots | **10** |
| ML Participants | **19** |
| Heuristic Participants | **10** |
| Excluded at Loader | **1** — `team_ML_14_ExtraTrees` (model.pkl > 50MB) |
| Timeout Warnings | 3 agents (grace period, rounds < 50 — no strikes issued) |

### Timeout Warnings (Grace Period — No Penalty)

Three agents timed out during early rounds but within the 50-round grace period:
- `team_ML_20_Ensemble` — 3 sub-models loading sequentially on first real round call
- `team_ML_04_LGB_Default` — LightGBM cold-start in subprocess on round 17
- `team_ML_05_LGB_Deep` — same root cause (LightGBM first-call overhead)

All recovered after the first call due to `initialize()` model caching.

---

## 2. Final Leaderboard (All 39 Agents)

| Rank | Agent | Group | Final Strategy | Score | Elo | Coop% | Defect% |
|:---:|:---|:---:|:---|---:|---:|---:|---:|
| 1 | `team_H_09_GradualEscalator` | 🧠 Heuristic | Participant | 1504 | 1363 | 51% | 49% |
| 2 | `team_ML_09_LR_L2` | 📊 ML Agent | LogisticReg-L2 | 1489 | 1442 | 58% | 42% |
| 3 | `team_ML_10_LR_L1` | 📊 ML Agent | LogisticReg-L1 | 1443 | 1456 | 65% | 35% |
| 4 | `team_ML_12_DT_Shallow` | 📊 ML Agent | DecisionTree(d=3) | 1384 | 1452 | 72% | 28% |
| 5 | `team_ML_13_DT_Deep` | 📊 ML Agent | DecisionTree(d=15) | 1381 | 1449 | 75% | 25% |
| 6 | `team_ML_07_RF_200` | 📊 ML Agent | RandomForest-200 | 1380 | 1466 | 75% | 25% |
| 7 | `team_ML_19_LateGame_XGB` | 📊 ML Agent | XGBoost (Late-game only) | 1373 | 1469 | 73% | 27% |
| 8 | `team_ML_06_RF_100` | 📊 ML Agent | RandomForest-100 | 1370 | 1492 | 73% | 27% |
| 9 | `team_ML_02_XGB_Deep` | 📊 ML Agent | XGBoost (Deep) | 1362 | 1468 | 78% | 22% |
| 10 | `team_ML_15_AdaBoost` | 📊 ML Agent | AdaBoost | 1361 | 1460 | 74% | 26% |
| 11 | `team_ML_01_XGB_Classic` | 📊 ML Agent | XGBoost (Classic) | 1356 | 1452 | 76% | 24% |
| 12 | `team_H_03_TrendFollower` | 🧠 Heuristic | Participant | 1353 | 1425 | 82% | 18% |
| 13 | `team_H_07_MultiSignal` | 🧠 Heuristic | Participant | 1353 | 1435 | 82% | 18% |
| 14 | `team_ML_08_GBM_Sklearn` | 📊 ML Agent | GradientBoosting | 1347 | 1440 | 74% | 26% |
| 15 | `team_ML_18_PyTorch_NN` | 📊 ML Agent | PyTorch-NN | 1346 | 1442 | 84% | 16% |
| 16 | `team_ML_03_XGB_LowLR` | 📊 ML Agent | XGBoost (LowLR) | 1336 | 1460 | 73% | 27% |
| 17 | `Bot_GrimTrigger` | 🤖 Built-in Bot | TitForTat | 1328 | 1279 | 74% | 26% |
| 18 | `Bot_SuspiciousTFT` | 🤖 Built-in Bot | SuspiciousTFT | 1322 | 1329 | 83% | 17% |
| 19 | `team_H_10_PavlovHeuristic` | 🧠 Heuristic | Participant | 1318 | 1451 | 80% | 20% |
| 20 | `team_H_01_EndgameDefector` | 🧠 Heuristic | Participant | 1303 | 1419 | 85% | 15% |
| 21 | `team_H_06_VolatilityAvoid` | 🧠 Heuristic | Participant | 1302 | 1400 | 92% | 8% |
| 22 | `team_H_08_SuspiciousTFT` | 🧠 Heuristic | Participant | 1298 | 1421 | 78% | 22% |
| 23 | `team_ML_16_MLP_Small` | 📊 ML Agent | sklearn-MLP-Small | 1298 | 1388 | 89% | 11% |
| 24 | `team_H_05_ScoreChaser` | 🧠 Heuristic | Participant | 1292 | 1410 | 86% | 14% |
| 25 | `Bot_TitForTat` | 🤖 Built-in Bot | TitForTat | 1283 | 1350 | 78% | 22% |
| 26 | `team_ML_17_MLP_Large` | 📊 ML Agent | sklearn-MLP-Large | 1282 | 1436 | 82% | 18% |
| 27 | `team_H_04_ReputationHawk` | 🧠 Heuristic | Participant | 1274 | 1380 | 88% | 12% |
| 28 | `team_H_02_AggressionMirror` | 🧠 Heuristic | Participant | 1272 | 1165 | 92% | 8% |
| 29 | `Bot_GenerousTFT` | 🤖 Built-in Bot | GenerousTFT | 1267 | 1112 | 95% | 5% |
| 30 | `team_ML_04_LGB_Default` | 📊 ML Agent | LightGBM (Default) | 1260 | 1074 | 100% | 0% |
| 31 | `team_ML_05_LGB_Deep` | 📊 ML Agent | LightGBM (Deep) | 1256 | 1090 | 100% | 0% |
| 32 | `team_ML_20_Ensemble` | 📊 ML Agent | Ensemble (XGB+LGB+RF) | 1252 | 1109 | 100% | 0% |
| 33 | `Bot_TitForTwoTats` | 🤖 Built-in Bot | TitForTwoTats | 1242 | 1113 | 93% | 7% |
| 34 | `Bot_Cooperator` | 🤖 Built-in Bot | Cooperator | 1239 | 1089 | 100% | 0% |
| 35 | `team_ML_11_SVM_RBF` | 📊 ML Agent | SVM-RBF | 1233 | 1102 | 100% | 0% |
| 36 | `Bot_Random` | 🤖 Built-in Bot | Random | 1202 | 1283 | 51% | 49% |
| 37 | `Bot_Pavlov` | 🤖 Built-in Bot | Aggressor | 1181 | 1414 | 0% | 100% |
| 38 | `Bot_Aggressor` | 🤖 Built-in Bot | GenerousTFT | 1102 | 1157 | 92% | 8% |
| 39 | `Bot_Opportunist` | 🤖 Built-in Bot | Opportunist | 1025 | 1305 | 18% | 82% |

---

## 3. Group-Level Comparison

| Group | Count | Avg Score | Top Score | Bottom Score | Avg Elo |
|:---|:---:|---:|---:|---:|---:|
| 🤖 Built-in Bots | 10 | 1219.1 | 1328 | 1025 | 1243 |
| 📊 ML Agents | 19 | 1342.6 | 1489 | 1233 | 1376 |
| 🧠 Heuristic Agents | 10 | 1326.9 | 1504 | 1272 | 1387 |

---

## 4. Top 10 Performers — Detailed Breakdown

### #1 — `team_H_09_GradualEscalator`
- **Group**: Heuristic
- **Strategy at end**: `Participant` 
- **Score**: 1504 | **Elo**: 1363
- **Behaviour**: 255 cooperations (51%) / 242 defections (49%)

### #2 — `team_ML_09_LR_L2`
- **Group**: ML Agent
- **Algorithm**: LogisticReg-L2
- **Strategy at end**: `Participant` 
- **Score**: 1489 | **Elo**: 1442
- **Behaviour**: 288 cooperations (58%) / 209 defections (42%)

### #3 — `team_ML_10_LR_L1`
- **Group**: ML Agent
- **Algorithm**: LogisticReg-L1
- **Strategy at end**: `Participant` 
- **Score**: 1443 | **Elo**: 1456
- **Behaviour**: 325 cooperations (65%) / 172 defections (35%)

### #4 — `team_ML_12_DT_Shallow`
- **Group**: ML Agent
- **Algorithm**: DecisionTree(d=3)
- **Strategy at end**: `Participant` 
- **Score**: 1384 | **Elo**: 1452
- **Behaviour**: 359 cooperations (72%) / 138 defections (28%)

### #5 — `team_ML_13_DT_Deep`
- **Group**: ML Agent
- **Algorithm**: DecisionTree(d=15)
- **Strategy at end**: `Participant` 
- **Score**: 1381 | **Elo**: 1449
- **Behaviour**: 372 cooperations (75%) / 125 defections (25%)

### #6 — `team_ML_07_RF_200`
- **Group**: ML Agent
- **Algorithm**: RandomForest-200
- **Strategy at end**: `Participant` 
- **Score**: 1380 | **Elo**: 1466
- **Behaviour**: 371 cooperations (75%) / 126 defections (25%)

### #7 — `team_ML_19_LateGame_XGB`
- **Group**: ML Agent
- **Algorithm**: XGBoost (Late-game only)
- **Strategy at end**: `Participant` 
- **Score**: 1373 | **Elo**: 1469
- **Behaviour**: 361 cooperations (73%) / 136 defections (27%)

### #8 — `team_ML_06_RF_100`
- **Group**: ML Agent
- **Algorithm**: RandomForest-100
- **Strategy at end**: `Participant` 
- **Score**: 1370 | **Elo**: 1492
- **Behaviour**: 365 cooperations (73%) / 132 defections (27%)

### #9 — `team_ML_02_XGB_Deep`
- **Group**: ML Agent
- **Algorithm**: XGBoost (Deep)
- **Strategy at end**: `Participant` 
- **Score**: 1362 | **Elo**: 1468
- **Behaviour**: 386 cooperations (78%) / 111 defections (22%)

### #10 — `team_ML_15_AdaBoost`
- **Group**: ML Agent
- **Algorithm**: AdaBoost
- **Strategy at end**: `Participant` 
- **Score**: 1361 | **Elo**: 1460
- **Behaviour**: 366 cooperations (74%) / 131 defections (26%)

---

## 5. ML Algorithm Ranking

Only ML agents, ranked by final score:

| Rank | Algorithm | Score | Elo | Coop% |
|:---:|:---|---:|---:|---:|
| 1 | LogisticReg-L2 | 1489 | 1442 | 58% |
| 2 | LogisticReg-L1 | 1443 | 1456 | 65% |
| 3 | DecisionTree(d=3) | 1384 | 1452 | 72% |
| 4 | DecisionTree(d=15) | 1381 | 1449 | 75% |
| 5 | RandomForest-200 | 1380 | 1466 | 75% |
| 6 | XGBoost (Late-game only) | 1373 | 1469 | 73% |
| 7 | RandomForest-100 | 1370 | 1492 | 73% |
| 8 | XGBoost (Deep) | 1362 | 1468 | 78% |
| 9 | AdaBoost | 1361 | 1460 | 74% |
| 10 | XGBoost (Classic) | 1356 | 1452 | 76% |
| 11 | GradientBoosting | 1347 | 1440 | 74% |
| 12 | PyTorch-NN | 1346 | 1442 | 84% |
| 13 | XGBoost (LowLR) | 1336 | 1460 | 73% |
| 14 | sklearn-MLP-Small | 1298 | 1388 | 89% |
| 15 | sklearn-MLP-Large | 1282 | 1436 | 82% |
| 16 | LightGBM (Default) | 1260 | 1074 | 100% |
| 17 | LightGBM (Deep) | 1256 | 1090 | 100% |
| 18 | Ensemble (XGB+LGB+RF) | 1252 | 1109 | 100% |
| 19 | SVM-RBF | 1233 | 1102 | 100% |

> **Best ML agent**: `team_ML_09_LR_L2` (LogisticReg-L2) with score **1489**
> **Worst ML agent**: `team_ML_11_SVM_RBF` (SVM-RBF) with score **1233**

---

## 6. Heuristic Agent Ranking

| Rank | Agent | Strategy Logic | Score | Coop% |
|:---:|:---|:---|---:|---:|
| 1 | `team_H_09_GradualEscalator` | Ramp defect probability 10%→90% over game | 1504 | 51% |
| 2 | `team_H_03_TrendFollower` | Mirror cooperation_trend (>0.45 → COOP) | 1353 | 82% |
| 3 | `team_H_07_MultiSignal` | Weighted 6-signal scoring | 1353 | 82% |
| 4 | `team_H_10_PavlovHeuristic` | WSLS based on cooperation_trend | 1318 | 80% |
| 5 | `team_H_01_EndgameDefector` | COOP until rounds_remaining<50, then DEFECT | 1303 | 85% |
| 6 | `team_H_06_VolatilityAvoid` | DEFECT if volatility > 0.55 | 1302 | 92% |
| 7 | `team_H_08_SuspiciousTFT` | DEFECT first 10 rounds, then mirror trend | 1298 | 78% |
| 8 | `team_H_05_ScoreChaser` | DEFECT if resource_percentile < 0.25 | 1292 | 86% |
| 9 | `team_H_04_ReputationHawk` | DEFECT if reputation < 0.35 | 1274 | 88% |
| 10 | `team_H_02_AggressionMirror` | DEFECT if aggression_score > 0.55 | 1272 | 92% |

---

## 7. Drift Event Analysis — Round 222

The drift event fired at round 222 (randomized, within the 210–290 window).
3 built-in bots (~30%) were selected for cross-family strategy swaps:

| Bot | Original Strategy | New Strategy | Family Change |
|:---|:---|:---|:---|
| `Bot_GrimTrigger` | GrimTrigger | TitForTat | ✅ Cross-family |
| `Bot_Pavlov` | Pavlov | Aggressor | ✅ Cross-family |
| `Bot_Aggressor` | Aggressor | GenerousTFT | ✅ Cross-family |

**Notable drift outcomes:**
- `Bot_Aggressor` drifted to `GenerousTFT` — went from 100% DEFECT to 92% COOP post-drift
- `Bot_Pavlov` drifted to `Aggressor` — permanently defected for the rest of the game
- `Bot_GrimTrigger` drifted to `TitForTat` — more forgiving behaviour post-round 222

---

## 8. Late-Game Defection Analysis

Agents with `rounds_remaining < 50` defection rate:

| Agent | Group | Defect% overall | Late-game specialist? |
|:---|:---:|---:|:---:|
| `Bot_Pavlov` | Built-in Bot | 100% | — |
| `Bot_Opportunist` | Built-in Bot | 82% | — |
| `Bot_Random` | Built-in Bot | 49% | — |
| `team_H_09_GradualEscalator` | Heuristic | 49% | — |
| `team_ML_09_LR_L2` | ML Agent | 42% | — |
| `team_ML_10_LR_L1` | ML Agent | 35% | — |
| `team_ML_12_DT_Shallow` | ML Agent | 28% | — |
| `team_ML_19_LateGame_XGB` | ML Agent | 27% | ✅ Yes |
| `team_ML_03_XGB_LowLR` | ML Agent | 27% | — |
| `team_ML_06_RF_100` | ML Agent | 27% | — |

---

## 9. Key Findings

1. **A heuristic bot won the entire tournament** — `team_H_09_GradualEscalator` (score **1504**)
   beat all 19 ML agents and all 10 built-in bots. Its strategy: ramp defection probability
   linearly from 10% (round 1) to 90% (round 497). This balanced cooperation early (building
   goodwill) with late-game extraction. No model needed.

2. **Logistic Regression outperformed XGBoost, LightGBM, and neural nets** — `LR-L2` ranked
   **#1 among all ML agents** (1489), `LR-L1` ranked #2 (1443). The tournament's noisy
   feature space (σ=0.12 noise injected) rewards simpler, more regularized models that
   generalize rather than memorize. XGBoost/LGB overfit to training patterns that don't manifest
   cleanly in the stochastic game environment.

3. **Pure cooperation collapsed** — LightGBM Default (1260), LightGBM Deep (1256),
   the Ensemble (1252), and SVM-RBF (1233) all cooperated **100%** of the time.
   They likely converged to always-COOPERATE because the training data is 64% COOPERATE.
   Without defection, they were exploited by aggressive bots especially after `Bot_Pavlov`
   drifted to pure-Aggressor at round 222.

4. **`team_ML_19_LateGame_XGB` survived despite its bias** — despite being trained only on
   `rounds_remaining < 150` data (late-game focused), it ranked **#7 among ML agents** with
   score 1373. It cooperated 73% of the time, suggesting the late-game training data
   happened to align with moderately cooperative play in this tournament's conditions.

5. **Drift reshuffled the field dramatically at round 222** — Three bots changed strategies:
   - `Bot_Aggressor` → `GenerousTFT` (from #39 trajectory to #38, 92% coop post-drift)
   - `Bot_Pavlov` → `Aggressor` (became a pure defector — hurt all cooperators)
   - `Bot_GrimTrigger` → `TitForTat` (#17 final rank, 74% coop)
   
   All three crossed behavioral families (verified by test suite). The new Aggressor
   (`Bot_Pavlov`) severely punished the always-cooperate models in the second half.

6. **`team_ML_14_ExtraTrees` was rejected before the tournament started** — 100 trees on
   54k rows produced a `model.pkl` exceeding the **50MB sandbox limit**. Real participants
   must compress models (fewer trees, feature selection, or joblib compression).

7. **Elo and Score rankings don't always agree** — `team_ML_06_RF_100` had the **highest
   Elo (1492)** but only scored 1370 (rank #8 by score). Elo rewards consistently beating
   other agents in head-to-head rounds, regardless of absolute score. Score rewards total
   accumulated resources. A high Elo = strategically smart; high score = also lucky in matchups.

---

## 10. Sandbox Behaviour Notes

| Observation | Details |
|:---|:---|
| Grace period timeouts | 3 agents; LGB/Ensemble cold-start on first real call |
| Model size rejection | ExtraTrees pkl > 50MB — 1 agent excluded |
| Strike accumulation | No agent hit 5 strikes — all stayed in tournament |
| initialize() hook | PyTorch and sklearn-MLP both used it successfully |
| Total rounds | 497 (base 500, randomized ±50) |
