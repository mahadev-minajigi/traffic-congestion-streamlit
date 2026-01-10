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

# ---------------- SESSION STATE ----------------
if "predicted" not in st.session_state:
    st.session_state.predicted = False

# ---------------- HEADER ----------------
st.title("🚦 Smart City Traffic Congestion Predictor")
st.markdown(
    "Predict **traffic congestion** using machine learning with confidence scores "
    "and traffic density visualization."
)

st.divider()

# ---------------- INPUT SECTION (INLINE – NO SIDEBAR) ----------------
st.subheader("🛠️ Traffic Inputs")

col1, col2, col3, col4 = st.columns(4)

with col1:
    hour_12 = st.selectbox("🕒 Hour", list(range(1, 13)))

with col2:
    am_pm = st.selectbox("⏱️ AM / PM", ["AM", "PM"])

with col3:
    day_name = st.selectbox(
        "📅 Day of Week",
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    )

with col4:
    avg_speed = st.slider("🚗 Avg Speed (km/h)", 5, 100, 40)

road_capacity = st.slider("🛣️ Road Capacity", 500, 5000, 3000)

dark_mode = st.toggle("🌙 Dark Mode")

# ---------------- DARK MODE ----------------
if dark_mode:
    st.markdown(
        """
        <style>
        body { background-color: #0e1117; color: white; }
        </style>
        """,
        unsafe_allow_html=True
    )

st.info("⬆️ Select time (AM/PM) and other inputs, then click **Predict Traffic Congestion**.")

# ---------------- TIME CONVERSION (AM/PM → 24 HR) ----------------
if am_pm == "AM":
    hour = hour_12 % 12        # 12 AM → 0
else:
    hour = (hour_12 % 12) + 12 # 12 PM → 12

# ---------------- FEATURE ENGINEERING ----------------
day_map = {
    "Monday": 0, "Tuesday": 1, "Wednesday": 2,
    "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6
}
day = day_map[day_name]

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

# ---------------- PREDICT BUTTON ----------------
if st.button("🚀 Predict Traffic Congestion"):
    st.session_state.predicted = True

# ---------------- RESULTS ----------------
if st.session_state.predicted:

    st.divider()
    colA, colB = st.columns([1.2, 1])

    with colA:
        st.subheader("📊 Prediction & Confidence")

        pred = model.predict(input_scaled)[0]
        probs = model.predict_proba(input_scaled)[0]
        confidence = round(max(probs) * 100, 2)

        if pred == 0:
            st.success(f"🟢 Low Congestion ({confidence}% confidence)")
            advice = [
                "Traffic is smooth",
                "Good time to travel",
                "No major delays expected"
            ]
        elif pred == 1:
            st.warning(f"🟡 Medium Congestion ({confidence}% confidence)")
            advice = [
                "Moderate delays expected",
                "Avoid peak junctions",
                "Plan buffer time"
            ]
        else:
            st.error(f"🔴 High Congestion ({confidence}% confidence)")
            advice = [
                "Heavy traffic expected",
                "Avoid travel if possible",
                "Use alternate routes"
            ]

        st.subheader("🧠 Traffic Advice")
        for tip in advice:
            st.markdown(f"- {tip}")

    with colB:
        st.subheader("🗺️ Traffic Density Map (Simulated)")

        map_data = pd.DataFrame({
            "lat": [12.97, 12.98, 12.99, 13.00, 12.96],
            "lon": [77.59, 77.60, 77.61, 77.62, 77.58],
            "traffic": [
                traffic_load,
                traffic_load * 0.9,
                traffic_load * 1.1,
                traffic_load * 0.8,
                traffic_load * 1.2
            ]
        })

        st.map(map_data)

    # ---------------- CHART ----------------
    st.divider()
    st.subheader("📈 Traffic Indicators")

    fig, ax = plt.subplots()
    ax.bar(
        ["Avg Speed", "Road Capacity", "Traffic Load"],
        [avg_speed, road_capacity, traffic_load]
    )
    ax.set_ylabel("Value")
    ax.set_title("Traffic Indicator Overview")
    st.pyplot(fig)

# ---------------- FOOTER ----------------
st.divider()
st.caption(
    "⚠️ Traffic map is a simulated visualization.\n\n"
    "🚀 Built by Mahadev M | Machine Learning • Python • Streamlit"
)
