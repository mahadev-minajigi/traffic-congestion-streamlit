import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load model & scaler
model = joblib.load("traffic_congestion_model.pkl")
scaler = joblib.load("scaler.pkl")

# Page config
st.set_page_config(
    page_title="Traffic Congestion Predictor",
    page_icon="🚦",
    layout="wide"
)

# ---------------- HEADER ----------------
st.title("🚦 Smart City Traffic Congestion Predictor")
st.markdown(
    """
    Predict **traffic congestion levels** using machine learning  
    based on **time and road conditions**.
    """
)

st.divider()

# ---------------- SIDEBAR INPUTS ----------------
st.sidebar.header("🔧 Input Parameters")

hour = st.sidebar.slider("Hour of Day", 0, 23, 8)
day = st.sidebar.selectbox("Day of Week (0=Mon, 6=Sun)", range(7))
avg_speed = st.sidebar.slider("Average Speed (km/h)", 5, 100, 40)
road_capacity = st.sidebar.slider("Road Capacity", 500, 5000, 3000)

# ---------------- FEATURE ENGINEERING ----------------
hour_sin = np.sin(2 * np.pi * hour / 24)
hour_cos = np.cos(2 * np.pi * hour / 24)
day_sin = np.sin(2 * np.pi * day / 7)
day_cos = np.cos(2 * np.pi * day / 7)

is_peak = 1 if (7 <= hour <= 10 or 17 <= hour <= 20) else 0
traffic_load = road_capacity / (avg_speed + 1)

input_df = pd.DataFrame([[
    0, 28, 2, 8, road_capacity, avg_speed,
    hour_sin, hour_cos, day_sin, day_cos,
    is_peak, traffic_load
]])

input_scaled = scaler.transform(input_df)

# ---------------- PREDICTION ----------------
st.subheader("📊 Prediction Result")

if st.button("🚀 Predict Traffic Congestion"):
    prediction = model.predict(input_scaled)[0]

    if prediction == 0:
        st.success("🟢 **Low Congestion** — Traffic is smooth.")
    elif prediction == 1:
        st.warning("🟡 **Medium Congestion** — Expect moderate delays.")
    else:
        st.error("🔴 **High Congestion** — Heavy traffic expected!")

# ---------------- EXPLANATION ----------------
st.divider()

st.subheader("ℹ️ How This Works")
st.markdown(
    """
    - The model uses **time-based patterns** (rush hours, weekdays)
    - Road usage is estimated using **traffic load**
    - A **Random Forest model** learns non-linear traffic behavior
    - Prediction focuses on detecting **high congestion early**
    """
)

# ---------------- FOOTER ----------------
st.divider()
st.caption("Built with ❤️ using Python, Scikit-learn & Streamlit")
