import pandas as pd
import os
import joblib

# -----------------------------
# Path setup
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Load data & model
# -----------------------------
df = pd.read_csv(os.path.join(DATA_DIR, "final_ml_dataset.csv"))
model = joblib.load(os.path.join(MODEL_DIR, "control_risk_model.pkl"))

X = df.drop(columns=["control_id", "control_failure"])

# -----------------------------
# Predict risk probability
# -----------------------------
risk_prob = model.predict_proba(X)[:, 1]
df["risk_probability"] = risk_prob

# -----------------------------
# Control Effectiveness Score
# -----------------------------
df["control_effectiveness_score"] = (
    100 - (df["risk_probability"] * 100)
).round(2)

# -----------------------------
# Risk Category
# -----------------------------
def risk_band(score):
    if score < 30:
        return "High Risk"
    elif score < 70:
        return "Medium Risk"
    else:
        return "Low Risk"

df["risk_category"] = df["control_effectiveness_score"].apply(risk_band)

# -----------------------------
# Explainability (Feature Importance)
# -----------------------------
importances = model.feature_importances_
features = X.columns

importance_df = pd.DataFrame({
    "feature": features,
    "importance": importances
}).sort_values(by="importance", ascending=False)

# -----------------------------
# Save outputs
# -----------------------------
df.to_csv(
    os.path.join(OUTPUT_DIR, "control_risk_scores.csv"),
    index=False
)

importance_df.to_csv(
    os.path.join(OUTPUT_DIR, "model_feature_importance.csv"),
    index=False
)

print("Risk scoring completed.")
print("\nTop Risk Drivers:")
print(importance_df.head())
