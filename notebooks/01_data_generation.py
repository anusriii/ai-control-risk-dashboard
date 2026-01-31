import pandas as pd
import numpy as np

np.random.seed(42)

# =========================
# 1. CONTROL METADATA
# =========================
n_controls = 25

control_metadata = pd.DataFrame({
    "control_id": [f"C{i:03d}" for i in range(1, n_controls + 1)],
    "control_type": np.random.choice(
        ["Preventive", "Detective"], n_controls
    ),
    "automation_level": np.round(
        np.random.uniform(0.1, 1.0, n_controls), 2
    ),
    "frequency": np.random.choice(
        ["Daily", "Weekly", "Monthly"], n_controls
    ),
    "owner_risk_score": np.random.randint(1, 6, n_controls)
})

# =========================
# 2. PROCESS ACTIVITY LOGS
# =========================
records = []

for _, ctrl in control_metadata.iterrows():
    for month in range(1, 13):
        exceptions = np.random.poisson(
            lam=(1 - ctrl["automation_level"]) * 5
        )
        rework = np.random.poisson(
            lam=(1 - ctrl["automation_level"]) * 3
        )
        delay_flag = 1 if (exceptions + rework) > 6 else 0

        records.append({
            "process_id": f"P{np.random.randint(100, 999)}",
            "control_id": ctrl["control_id"],
            "task_duration": np.random.randint(15, 120),
            "exception_count": exceptions,
            "rework_count": rework,
            "delay_flag": delay_flag,
            "volume": np.random.randint(80, 500),
            "month": month
        })

process_activity = pd.DataFrame(records)

# =========================
# 3. TARGET LABEL
# =========================
process_activity["control_failure"] = (
    (process_activity["exception_count"] > 5) |
    (process_activity["rework_count"] > 4) |
    (process_activity["delay_flag"] == 1)
).astype(int)

# =========================
# =========================
# 4. SAVE DATA (PATH SAFE)
# =========================
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

os.makedirs(DATA_DIR, exist_ok=True)

control_metadata.to_csv(
    os.path.join(DATA_DIR, "control_metadata.csv"), index=False
)
process_activity.to_csv(
    os.path.join(DATA_DIR, "process_activity.csv"), index=False
)
