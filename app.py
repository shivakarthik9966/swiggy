import streamlit as st
import pickle
import pandas as pd
import numpy as np


# Load model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# Load scaler
with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

# Load one hot encoder
with open("ohe.pkl", "rb") as file:
    ohe = pickle.load(file)

# Load ordinal encoder
with open("ordinal_encoder.pkl", "rb") as file:
    ordinal_encoder = pickle.load(file)

st.title("Swiggy Delivery Time Prediction")
col1, col2, col3 = st.columns(3)

with col1:
    st.header("🚴 Delivery Partner Details")

    age = st.number_input("Age", 18, 60, 25)
    ratings = st.slider("Rating", 1.0, 5.0, 4.5)

    vehicle_condition = st.number_input(
    "Vehicle Condition (0 = Poor, 1 = Average, 2 = Good, 3 = Excellent)",
    min_value=0,
    max_value=3,
    value=2

    )
    multiple_deliveries = st.number_input(
        "Multiple Deliveries",
        0, 5, 1
    )

with col2:
    st.header("📦 Order Details")

    order_day = st.number_input("Order Day", 1, 31, 15)
    order_month = st.number_input("Order Month", 1, 12, 7)

    order_day_of_week = st.selectbox(
    "Day of Week",
    ['monday', 'tuesday', 'wednesday',
     'thursday', 'friday', 'saturday', 'sunday']
)
    order_time_of_day = st.selectbox(
    "Time of Day",
    ['morning', 'afternoon', 'evening', 'night', 'after_midnight']
)

    is_weekend = st.selectbox(
    "Is Weekend? (0 = 'NO' , 1 = 'Yes')",
    [0, 1]
    )

    pickup_time_minutes = st.number_input(
        "Pickup Time",
        0, 60, 15
    )

    order_time_hour = st.number_input(
        "Order Hour",
        0, 23, 14
    )

with col3:
    st.header("🌍 Geographical Details")

    distance = st.number_input(
        "Distance",
        0.0, 50.0, 5.0
    )

    weather = st.selectbox(
        "Weather",
        ['sunny', 'stormy', 'sandstorms',
         'cloudy', 'fog', 'windy']
    )

    city_name = st.selectbox(
        "City",
        ['HYD', 'CHEN', 'BANG']
    )

    traffic = st.selectbox(
        "Traffic",
        ['low', 'medium', 'high', 'jam']
    )


if st.button("Predict Delivery Time"):

    numerical_df = pd.DataFrame({
        "age":[age],
        "ratings":[ratings],
        "vehicle_condition":[vehicle_condition],
        "multiple_deliveries":[multiple_deliveries],
        "order_day":[order_day],
        "order_month":[order_month],
        "is_weekend":[is_weekend],
        "pickup_time_minutes":[pickup_time_minutes],
        "order_time_hour":[order_time_hour],
        "distance":[distance]
    })

    ohe_df = pd.DataFrame({
        "weather":[weather],
        "city_name":[city_name],
        "order_day_of_week":[order_day_of_week],
        "order_time_of_day":[order_time_of_day]
    })

    ordinal_df = pd.DataFrame({
        "traffic":[traffic]
    })

    scaled_numerical = scaler.transform(numerical_df)

    traffic_encoded = ordinal_encoder.transform(ordinal_df)

    ohe_encoded = ohe.transform(ohe_df)

    final_input = np.concatenate(
        [
            scaled_numerical,
            traffic_encoded,
            ohe_encoded
        ],
        axis=1
    )

    prediction = model.predict(final_input)

    st.success(
        f"Estimated Delivery Time: {prediction[0]:.2f} minutes"
    )