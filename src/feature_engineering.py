import pandas as pd
import os

# -----------------------------
# Path setup
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

# -----------------------------
# Load data
# -----------------------------
process = pd.read_csv(os.path.join(DATA_DIR, "process_activity.csv"))
controls = pd.read_csv(os.path.join(DATA_DIR, "control_metadata.csv"))

# -----------------------------
# Aggregate process metrics per control
# -----------------------------
agg = process.groupby("control_id").agg({
    "task_duration": "mean",
    "exception_count": "mean",
    "rework_count": "mean",
    "delay_flag": "mean",
    "volume": "mean",
    "control_failure": "max"
}).reset_index()

agg.rename(columns={
    "task_duration": "avg_task_duration",
    "exception_count": "exception_rate",
    "rework_count": "rework_rate",
    "delay_flag": "delay_rate",
    "volume": "avg_volume"
}, inplace=True)

# -----------------------------
# Merge with control metadata
# -----------------------------
df = agg.merge(controls, on="control_id", how="left")

# -----------------------------
# Encode categorical features
# -----------------------------
df["control_type"] = df["control_type"].map({
    "Preventive": 1,
    "Detective": 0
})

df["frequency"] = df["frequency"].map({
    "Daily": 3,
    "Weekly": 2,
    "Monthly": 1
})

# -----------------------------
# Save final dataset
# -----------------------------
OUTPUT_PATH = os.path.join(DATA_DIR, "final_ml_dataset.csv")
df.to_csv(OUTPUT_PATH, index=False)

print("Feature engineering completed. Dataset saved.")
print(df.head())
