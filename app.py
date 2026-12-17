
import streamlit as st
import pandas as pd
import joblib

# Load trained model and feature names
model = joblib.load("alloylens_model.pkl")
features = joblib.load("alloylens_features.pkl")

# Page configuration
st.set_page_config(
    page_title="AlloyLens",
    page_icon="🔬",
    layout="wide"
)

# Application heading
st.title("🔬 AlloyLens")
st.subheader("Steel Yield Strength Predictor")

st.write(
    "Predict the yield strength of steel alloys "
    "using their elemental composition."
)

st.info(
    "Enter the atomic percentages of each element. "
    "All values must add up to 100%."
)

# Input fields
st.header("1. Alloy Composition")

composition = {}

columns = st.columns(4)

for i, element in enumerate(features):
    with columns[i % 4]:
        composition[element] = st.number_input(
            f"{element} (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=0.1,
            key=element
        )

# Calculate total percentage
total = sum(composition.values())

st.write(f"**Total composition: {total:.2f}%**")

# Prediction
if st.button("Predict Yield Strength", type="primary"):

    if abs(total - 100.0) > 0.01:
        st.error(
            "Composition must add up to 100%. "
            "Please correct your inputs."
        )

    elif total == 0:
        st.error("Please enter a valid composition.")

    else:
        # Convert percentages to atomic fractions
        input_data = pd.DataFrame(
            [[composition[element] / 100 for element in features]],
            columns=features
        )

        # Generate prediction
        prediction = model.predict(input_data)[0]

        st.header("2. Prediction Result")

        st.metric(
            label="Predicted Yield Strength",
            value=f"{prediction:.2f} MPa"
        )

        st.success("Prediction completed!")

        st.caption(
            "This is an ML estimate based on composition. "
            "Actual yield strength also depends on processing, "
            "heat treatment and microstructure."
        )
