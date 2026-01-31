import streamlit as st
import pandas as pd
import os

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="AI Control Risk Dashboard",
    layout="wide"
)

st.title("AI-Driven Control Effectiveness & Risk Scoring System")

# -----------------------------
# Load data
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

risk_df = pd.read_csv(
    os.path.join(OUTPUT_DIR, "control_risk_scores.csv")
)
importance_df = pd.read_csv(
    os.path.join(OUTPUT_DIR, "model_feature_importance.csv")
)

# -----------------------------
# KPIs
# -----------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "High Risk Controls",
        risk_df[risk_df["risk_category"] == "High Risk"].shape[0]
    )

with col2:
    st.metric(
        "Medium Risk Controls",
        risk_df[risk_df["risk_category"] == "Medium Risk"].shape[0]
    )

with col3:
    st.metric(
        "Low Risk Controls",
        risk_df[risk_df["risk_category"] == "Low Risk"].shape[0]
    )

st.divider()

# -----------------------------
# Control Risk Table
# -----------------------------
st.subheader("Control Risk Overview")

st.dataframe(
    risk_df[[
        "control_id",
        "control_effectiveness_score",
        "risk_category",
        "risk_probability"
    ]].sort_values("control_effectiveness_score")
)

# -----------------------------
# Top Risk Drivers
# -----------------------------
st.subheader("Top Risk Drivers (Model Explainability)")

st.bar_chart(
    importance_df.set_index("feature").head(6)
)

# -----------------------------
# Control Drill-down
# -----------------------------
st.subheader("Control Drill-Down")

selected_control = st.selectbox(
    "Select a Control ID",
    risk_df["control_id"].unique()
)

control_data = risk_df[
    risk_df["control_id"] == selected_control
]

st.write(control_data)
