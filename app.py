
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="India Weather Prediction", page_icon="🌦️")

st.title("🇮🇳 India Weather Prediction")
st.write("Predict whether it will rain tomorrow using Machine Learning.")

# Load dataset and model
df = pd.read_csv("dataset/cleaned_india_weather.csv")
model = joblib.load("model/india_rain_prediction_model.pkl")

# ---------------- GRAPHS ----------------

st.header("📊 Indian Weather Analysis")

# Graph 1: Maximum Temperature
st.subheader("1. Maximum Temperature")
fig, ax = plt.subplots()
ax.hist(df["temperature_2m_max"], bins=30)
ax.set_xlabel("Maximum Temperature")
ax.set_ylabel("Number of Days")
st.pyplot(fig)
plt.close(fig)

# Graph 2: Rainfall
st.subheader("2. Rainfall")
fig, ax = plt.subplots()
ax.hist(df["precipitation_sum"], bins=30)
ax.set_xlabel("Rainfall (mm)")
ax.set_ylabel("Number of Days")
st.pyplot(fig)
plt.close(fig)

# Graph 3: Humidity
st.subheader("3. Humidity")
fig, ax = plt.subplots()
ax.hist(df["relative_humidity_2m_mean"], bins=30)
ax.set_xlabel("Humidity")
ax.set_ylabel("Number of Days")
st.pyplot(fig)
plt.close(fig)

# Graph 4: Tomorrow's Rain
st.subheader("4. Rain Tomorrow")
fig, ax = plt.subplots()
df["rain_tomorrow"].value_counts().sort_index().plot(
    kind="bar", ax=ax
)
ax.set_xlabel("0 = No Rain, 1 = Rain")
ax.set_ylabel("Number of Days")
st.pyplot(fig)
plt.close(fig)

# ---------------- PREDICTION ----------------

st.header("🌧️ Rain Prediction")

city = st.selectbox(
    "Select Indian City",
    sorted(df["city"].unique())
)

city_data = df[df["city"] == city]

X_columns = [
    col for col in df.columns
    if col not in ["rain_tomorrow", "date"]
]

input_data = {}

st.subheader("Enter Today's Weather Details")

for col in X_columns:
    if col == "city":
        input_data[col] = city

    elif pd.api.types.is_numeric_dtype(df[col]):
        value = float(city_data[col].median())

        input_data[col] = st.number_input(
            col.replace("_", " ").title(),
            value=value
        )

if st.button("Predict Tomorrow's Rain"):
    input_df = pd.DataFrame([input_data], columns=X_columns)

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("Rain is predicted tomorrow ☔")
    else:
        st.success("No rain is predicted tomorrow ☀️")

    st.write(
        "Rain Probability:",
        round(probability * 100, 2),
        "%"
    )

st.caption(
    "Educational ML project based on historical Indian weather data."
)
