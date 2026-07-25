import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# ==========================
# Load CSV
# ==========================

df = pd.read_csv("data/weather_data.csv")

print("CSV Loaded Successfully!")

print(df.head())

# ==========================
# Create Time Index
# ==========================

df["Time_Index"] = range(len(df))

# ==========================
# Remove Missing Values
# ==========================

df.dropna(inplace=True)

# ==========================
# Features
# ==========================

X = df[[
    "Time_Index",
    "Min_Temp_C",
    "Max_Temp_C",
    "Avg_Temp_C"
]]

y = df["Temperature_C"]

# ==========================
# Train Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# Train Model
# ==========================

print("Training Random Forest...")

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)

model.fit(X_train, y_train)

print("Training Completed!")

# ==========================
# Prediction
# ==========================

prediction = model.predict(X_test)

print("MAE :", mean_absolute_error(y_test, prediction))
print("R2 Score :", r2_score(y_test, prediction))

# ==========================
# Save Model
# ==========================

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/weather_model.pkl")

print("Model Saved Successfully!")

# ==========================
# Plot
# ==========================

os.makedirs("graphs", exist_ok=True)

plt.figure(figsize=(12,6))

plt.plot(
    y_test.values,
    label="Actual Temperature",
    linewidth=2
)

plt.plot(
    prediction,
    label="Predicted Temperature",
    linewidth=2
)

plt.title("Weather Prediction")

plt.xlabel("Samples")

plt.ylabel("Temperature (°C)")

plt.legend()

plt.grid(True)

plt.savefig("graphs/model_accuracy.png")

plt.show()

print("Project Completed!")