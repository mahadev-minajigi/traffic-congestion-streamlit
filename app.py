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

# ---------------- HEADER ----------------
st.title("🚦 Smart City Traffic Congestion Predictor")
st.markdown(
    "A machine learning powered system to **predict urban traffic congestion** "
    "and provide **actionable traffic insights**."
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

# ---------------- MAIN SECTION ----------------
col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("📊 Prediction Result")

    if st.button("🚀 Predict Traffic Congestion"):
        prediction = model.predict(input_scaled)[0]

        if prediction == 0:
            st.success("🟢 **Low Congestion**")
            advice = [
                "Traffic is smooth 🚘",
                "Good time to travel",
                "No major delays expected"
            ]
        elif prediction == 1:
            st.warning("🟡 **Medium Congestion**")
            advice = [
                "Expect moderate delays",
                "Avoid peak junctions",
                "Plan buffer time"
            ]
        else:
            st.error("🔴 **High Congestion**")
            advice = [
                "Heavy traffic expected 🚦",
                "Avoid travel if possible",
                "Use alternate routes",
                "Consider delaying your trip"
            ]

        # ---------------- TRAFFIC ADVICE ----------------
        st.subheader("🧠 Traffic Advice")
        for tip in advice:
            st.markdown(f"- {tip}")

with col2:
    st.subheader("📈 Traffic Indicators")

    indicators = {
        "Average Speed": avg_speed,
        "Road Capacity": road_capacity,
        "Traffic Load": round(traffic_load, 2)
    }

    fig, ax = plt.subplots()
    ax.bar(indicators.keys(), indicators.values())
    ax.set_ylabel("Value")
    ax.set_title("Traffic Indicator Overview")

    st.pyplot(fig)

# ---------------- HOW IT WORKS ----------------
st.divider()
st.subheader("ℹ️ How This System Works")

st.markdown(
    """
    - Uses **Random Forest Machine Learning model**
    - Learns non-linear traffic patterns
    - Applies **cyclical encoding** for time
    - Detects **rush hours & traffic load**
    - Designed for **smart city use-cases**
    """
)

# ---------------- FOOTER ----------------
st.divider()
st.caption(
    "🚀 Built by Mahadev M | Python • Scikit-learn • Streamlit"
)
