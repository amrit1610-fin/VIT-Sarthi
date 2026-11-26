# train_models.py
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from app.core.constants import STATE_SEDI_SCORES, BOARD_RIGOR_SCORES

os.makedirs("weights", exist_ok=True)
np.random.seed(42)
N = 1000

sedi_values = list(STATE_SEDI_SCORES.values())
board_values = list(BOARD_RIGOR_SCORES.values())

# --- PHASE 1: Realistic Baseline Data ---
X_phase1 = pd.DataFrame({
    "math_score": np.random.randint(35, 100, N),
    "physics_score": np.random.randint(35, 100, N),
    "cs_score": np.random.randint(35, 100, N),
    "board_encoded": np.random.choice(board_values, N),
    "school_type_encoded": np.random.randint(0, 2, N),
    "state_sedi_score": np.random.choice(sedi_values, N),
})

# Composite Readiness Score (0 to 100):
# 75% Academic Marks + 15% Board Curriculum Alignment + 10% State SEDI Ecosystem
avg_marks = (X_phase1["math_score"] + X_phase1["physics_score"] + X_phase1["cs_score"]) / 3
readiness = (0.75 * avg_marks) + (15.0 * X_phase1["board_encoded"]) + (10.0 * X_phase1["state_sedi_score"])

# At-Risk (1) if composite readiness < 65
y_phase1 = (readiness < 65.0).astype(int)

model1 = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
model1.fit(X_phase1, y_phase1)
joblib.dump(model1, "weights/phase1_model.joblib")

# --- PHASE 2: Realistic Dynamic Data (CATs out of 50) ---
X_phase2 = X_phase1.copy()
X_phase2["attendance_pct"] = np.random.randint(40, 100, N)
X_phase2["cat1_score"] = np.random.randint(10, 51, N)  # Out of 50
X_phase2["cat2_score"] = np.random.randint(10, 51, N)  # Out of 50

# Rule: At-Risk (1) if attendance < 75% OR average CAT score < 25/50 (50%)
cat_avg = (X_phase2["cat1_score"] + X_phase2["cat2_score"]) / 2
y_phase2 = ((X_phase2["attendance_pct"] < 75) | (cat_avg < 25)).astype(int)

model2 = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
model2.fit(X_phase2, y_phase2)
joblib.dump(model2, "weights/phase2_model.joblib")