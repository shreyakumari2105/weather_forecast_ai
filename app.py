import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import timedelta
import plotly.graph_objects as go

st.set_page_config(
    page_title="AI Weather Forecast Dashboard",
    page_icon="🌦️",
    layout="wide"
)

# ==========================
# Load Model
# ==========================

MODEL_PATH = "models/weather_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model not found! Please train the model first.")
    st.stop()

model = joblib.load(MODEL_PATH)

# ==========================
# Load CSV
# ==========================

DATA_PATH = "data/weather_data.csv"

if not os.path.exists(DATA_PATH):
    st.error("❌ weather_data.csv not found!")
    st.stop()

df = pd.read_csv(DATA_PATH)

df["Time_Index"] = range(len(df))

# ==========================
# Latest Values
# ==========================

current_temp = df["Temperature_C"].iloc[-1]
min_temp = df["Min_Temp_C"].iloc[-1]
max_temp = df["Max_Temp_C"].iloc[-1]
avg_temp = df["Avg_Temp_C"].iloc[-1]
weather = df["Weather_Label"].iloc[-1]

time_index = df["Time_Index"].iloc[-1]

# ==========================
# AI Prediction
# ==========================

features = np.array([[
    time_index,
    min_temp,
    max_temp,
    avg_temp
]])

prediction = model.predict(features)[0]

# ==========================
# Dashboard Title
# ==========================

st.title("🌦️ AI Weather Forecast Dashboard")

st.write("Live LM35 Temperature Monitoring & AI Prediction")

# ==========================
# Cards
# ==========================

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "🌡 Current Temperature",
        f"{current_temp:.2f} °C"
    )

with c2:
    st.metric(
        "🤖 AI Prediction",
        f"{prediction:.2f} °C"
    )

with c3:
    st.metric(
        "🌤 Weather",
        weather
    )

c4, c5 = st.columns(2)

with c4:
    st.metric(
        "📉 Minimum",
        f"{min_temp:.2f} °C"
    )

with c5:
    st.metric(
        "📈 Maximum",
        f"{max_temp:.2f} °C"
    )

st.metric(
    "📊 Average Temperature",
    f"{avg_temp:.2f} °C"
)

# ==========================
# Historical Graph
# ==========================

st.subheader("📈 Historical Temperature")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        y=df["Temperature_C"],
        mode="lines",
        name="Temperature"
    )
)

fig.update_layout(
    height=450,
    xaxis_title="Reading",
    yaxis_title="Temperature (°C)"
)

st.plotly_chart(
    fig,
    use_container_width=True
)
# ==========================================
# Future Forecast
# ==========================================

st.subheader("🔮 AI Future Temperature Forecast")

future_steps = 24

future_predictions = []

future_times = []

current_time_index = time_index

for i in range(future_steps):

    current_time_index += 1

    future_input = np.array([[
        current_time_index,
        min_temp,
        max_temp,
        avg_temp
    ]])

    pred = model.predict(future_input)[0]

    future_predictions.append(pred)

    future_times.append(f"Step {i+1}")

# ==========================================
# Forecast DataFrame
# ==========================================

forecast_df = pd.DataFrame({
    "Future Time": future_times,
    "Predicted Temperature (°C)": np.round(future_predictions,2)
})

# Save Forecast CSV
os.makedirs("data", exist_ok=True)

forecast_df.to_csv(
    "data/future_forecast.csv",
    index=False
)

# ==========================================
# Forecast Graph
# ==========================================

fig2 = go.Figure()

fig2.add_trace(
    go.Scatter(
        x=forecast_df["Future Time"],
        y=forecast_df["Predicted Temperature (°C)"],
        mode="lines+markers",
        name="Forecast"
    )
)

fig2.update_layout(
    height=450,
    xaxis_title="Future Readings",
    yaxis_title="Temperature (°C)"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# ==========================================
# Forecast Table
# ==========================================

st.subheader("📋 Forecast Table")

st.dataframe(
    forecast_df,
    use_container_width=True
)

# ==========================================
# Download Button
# ==========================================

with open("data/future_forecast.csv","rb") as file:

    st.download_button(
        label="📥 Download Forecast CSV",
        data=file,
        file_name="future_forecast.csv",
        mime="text/csv"
    )