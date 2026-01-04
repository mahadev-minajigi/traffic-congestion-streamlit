import streamlit as st
import numpy as np
import pandas as pd
import joblib

model = joblib.load("traffic_congestion_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("🚦 Traffic Congestion Predictor")

hour = st.slider("Hour", 0, 23, 8)
day = st.selectbox("Day (0=Mon)", range(7))
speed = st.slider("Avg Speed", 5, 100, 40)
capacity = st.slider("Road Capacity", 500, 5000, 3000)

hour_sin = np.sin(2 * np.pi * hour / 24)
hour_cos = np.cos(2 * np.pi * hour / 24)
day_sin = np.sin(2 * np.pi * day / 7)
day_cos = np.cos(2 * np.pi * day / 7)
is_peak = 1 if (7 <= hour <= 10 or 17 <= hour <= 20) else 0
traffic_load = capacity / (speed + 1)

input_df = pd.DataFrame([[0, 28, 2, 8, capacity, speed,
                          hour_sin, hour_cos, day_sin, day_cos,
                          is_peak, traffic_load]])

input_scaled = scaler.transform(input_df)

if st.button("Predict"):
    pred = model.predict(input_scaled)[0]
    st.success(["Low", "Medium", "High"][pred])
