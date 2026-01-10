import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ---------------- LOAD MODEL ----------------
model = joblib.load("traffic_congestion_model.pkl")
scaler = joblib.load("scaler.pkl")

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Smart Traffic Predictor",
    page_icon="🚦",
    layout="wide"
)

# ---------------- DARK MODE ----------------
dark_mode = st.sidebar.toggle("🌙 Dark Mode")

if dark_mode:
    st.markdown(
        """
        <style>
        body { background-color: #0e1117; color: white; }
        </style>
        """,
        unsafe_allow_html=True
    )

# ---------------- HEADER ----------------
st.title("🚦 Smart City Traffic Congestion Predictor")
st.markdown(
    """
    A **machine learning powered system** that predicts traffic congestion  
    and visualizes **model-driven traffic density** for smart-city planning.
    """
)

st.divider()

# ---------------- SIDEBAR INPUTS ----------------
st.sidebar.header("🛠️ Traffic Inputs")

hour = st.sidebar.slider("🕒 Hour of Day", 0, 23, 8)

day_name = st.sidebar.selectbox(
    "📅 Day of Week",
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
)

day_map = {
    "Monday": 0, "Tuesday": 1, "Wednesday": 2,
    "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6
}
day = day_map[day_name]

avg_speed = st.sidebar.slider("🚗 Average Speed (km/h)", 5, 100, 40)
road_capacity = st.sidebar.slider("🛣️ Road Capacity", 500, 5000, 3000)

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

# ---------------- MAIN LAYOUT ----------------
col1, col2 = st.columns([1.2, 1])

# ================= LEFT COLUMN =================
with col1:
    st.subheader("📊 Prediction & Confidence")

    if st.button("🚀 Predict Traffic Congestion"):
        pred = model.predict(input_scaled)[0]
        probs = model.predict_proba(input_scaled)[0]
        confidence = round(max(probs) * 100, 2)

        if pred == 0:
            st.success("🟢 Low Congestion")
            advice = [
                "Traffic is smooth",
                "Good time to travel",
                "No major delays expected"
            ]
        elif pred == 1:
            st.warning("🟡 Medium Congestion")
            advice = [
                "Moderate delays expected",
                "Avoid peak junctions",
                "Plan buffer time"
            ]
        else:
            st.error("🔴 High Congestion")
            advice = [
                "Heavy traffic expected",
                "Avoid travel if possible",
                "Use alternate routes",
                "Consider delaying your trip"
            ]

        st.markdown(f"**Confidence:** {confidence}%")

        st.subheader("🧠 Traffic Advice")
        for tip in advice:
            st.markdown(f"- {tip}")

# ================= RIGHT COLUMN =================
with col2:
    st.subheader("🗺️ Predicted Traffic Density Map")

    if 'pred' in locals():
        if pred == 2:
            n_points = 120
            note = "🔴 High density (ML predicted)"
        elif pred == 1:
            n_points = 60
            note = "🟠 Medium density (ML predicted)"
        else:
            n_points = 25
            note = "🟢 Low density (ML predicted)"

        # Bengaluru city center (example)
        lat_center, lon_center = 12.9716, 77.5946

        map_df = pd.DataFrame({
            "lat": lat_center + np.random.normal(0, 0.01, n_points),
            "lon": lon_center + np.random.normal(0, 0.01, n_points)
        })

        st.map(map_df)
        st.caption(note)
    else:
        st.info("Run prediction to visualize traffic density")

# ---------------- CHART ----------------
st.divider()
st.subheader("📈 Traffic Indicators")

fig, ax = plt.subplots()
ax.bar(
    ["Average Speed", "Road Capacity", "Traffic Load"],
    [avg_speed, road_capacity, traffic_load]
)
ax.set_ylabel("Value")
ax.set_title("Traffic Indicator Overview")
st.pyplot(fig)

# ---------------- HOW IT WORKS ----------------
st.divider()
st.subheader("ℹ️ How This Works")

st.markdown(
    """
    - Uses a **Random Forest ML model** trained on realistic traffic patterns  
    - Applies **cyclical encoding** for time features  
    - Shows **prediction confidence** using model probabilities  
    - Visualizes **traffic density simulated from ML output**  
    - Designed for **smart-city decision support**, not fake real-time data
    """
)

# ---------------- FOOTER ----------------
st.divider()
st.caption("🚀 Built by Mahadev M | Machine Learning • Python • Streamlit")
