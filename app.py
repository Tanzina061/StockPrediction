import streamlit as st
import joblib
import pandas as pd

# Load trained models
linear_model = joblib.load("linear_model.pkl")
decision_tree_model = joblib.load("decision_tree_model.pkl")
random_forest_model = joblib.load("random_forest_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Stock Market Prediction",
    page_icon="📈",
    layout="centered"
)

# Title
st.title("📈 Stock Market Prediction")
st.write("Enter the stock values below to predict the Close Price.")

# User input
open_price = st.number_input("Open Price", min_value=0.0, format="%.4f")
high_price = st.number_input("High Price", min_value=0.0, format="%.4f")
low_price = st.number_input("Low Price", min_value=0.0, format="%.4f")
volume = st.number_input("Volume", min_value=0.0)

# Prediction
if st.button("Predict"):

    input_data = pd.DataFrame({
        "Open": [open_price],
        "High": [high_price],
        "Low": [low_price],
        "Volume": [volume]
    })

    linear_prediction = linear_model.predict(input_data)
    decision_prediction = decision_tree_model.predict(input_data)
    random_prediction = random_forest_model.predict(input_data)

    st.subheader("Prediction Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Linear Regression", f"{linear_prediction[0]:.4f}")

    with col2:
        st.metric("Decision Tree", f"{decision_prediction[0]:.4f}")

    with col3:
        st.metric("Random Forest", f"{random_prediction[0]:.4f}")

    st.markdown("---")

    st.success(f"Best Model Prediction: {random_prediction[0]:.4f}")

    st.write("**Best Model:** Random Forest Regressor")
    st.write("**Technique:** Regression")