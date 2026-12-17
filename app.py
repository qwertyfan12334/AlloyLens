
import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Configuration
# -----------------------------

st.set_page_config(
    page_title="AlloyLens",
    page_icon="🔬",
    layout="wide"
)
st.write("DEBUG THEME:", st.get_option("theme.backgroundColor"))

model = joblib.load("alloylens_model.pkl")
features = joblib.load("alloylens_features.pkl")

# -----------------------------
# Sample composition
# -----------------------------

sample = {
    "Fe": 75.0, "C": 5.0, "Mn": 5.0, "Si": 3.0,
    "Cr": 4.0, "Ni": 3.0, "Mo": 1.0, "V": 1.0,
    "Nb": 0.0, "Co": 0.0, "Al": 1.0, "Ti": 1.0,
    "N": 0.0, "W": 1.0
}

# -----------------------------
# Header
# -----------------------------

st.title("🔬 AlloyLens")
st.subheader("Steel Yield Strength Predictor")

st.write(
    "A machine learning tool for estimating steel yield "
    "strength from elemental composition."
)

st.divider()

# -----------------------------
# Model performance
# -----------------------------

st.header("Model Performance")

c1, c2, c3 = st.columns(3)

c1.metric("Test MAE", "69.74 MPa")
c2.metric("Test RMSE", "94.82 MPa")
c3.metric("Test R²", "0.870")

st.caption(
    "Held-out test set results. "
    "Five-fold cross-validation: "
    "MAE 85.18 ± 13.29 MPa | "
    "R² 0.845 ± 0.081."
)

st.divider()

# -----------------------------
# Composition input
# -----------------------------

st.header("1. Alloy Composition")

st.write(
    "Enter the atomic percentage of each element. "
    "The total must equal 100%."
)

if st.button("Load demonstration composition"):
    for element in features:
        st.session_state[element] = sample[element]

composition = {}
columns = st.columns(4)

for i, element in enumerate(features):
    with columns[i % 4]:
        composition[element] = st.number_input(
            f"{element} (atomic %)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=0.1,
            key=element
        )

total = sum(composition.values())

st.write(f"**Total: {total:.2f}%**")

if abs(total - 100) < 0.01:
    st.success("Composition total is valid.")
else:
    st.warning("Composition must total 100%.")

# -----------------------------
# Prediction
# -----------------------------

if st.button("Predict Yield Strength", type="primary"):

    if abs(total - 100) > 0.01:
        st.error("Please make the total equal 100%.")

    else:
        input_data = pd.DataFrame(
            [[composition[e] / 100 for e in features]],
            columns=features
        )

        prediction = model.predict(input_data)[0]

        st.divider()
        st.header("2. Prediction")

        st.metric(
            "Predicted Yield Strength",
            f"{prediction:.2f} MPa"
        )

        st.caption(
            "This is a model estimate. Actual yield strength also "
            "depends on processing, heat treatment and microstructure."
        )

        st.subheader("Composition Distribution")

        chart_data = pd.DataFrame({
            "Element": features,
            "Atomic percentage": [
                composition[e] for e in features
            ]
        }).set_index("Element")

        st.bar_chart(chart_data)

# -----------------------------
# Feature importance
# -----------------------------

st.divider()
st.header("3. Model Feature Importance")

importance = pd.DataFrame({
    "Element": features,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

st.bar_chart(
    importance.set_index("Element")
)

st.caption(
    "Feature importance indicates predictive reliance, "
    "not direct physical causation."
)

# -----------------------------
# Project information
# -----------------------------

st.divider()
st.header("About AlloyLens")

st.write("""
AlloyLens uses the Matbench steels dataset to train an
Extra Trees Regression model.

- Dataset: 312 steel samples
- Input: 14 elemental atomic fractions
- Output: Predicted yield strength in MPa
- Algorithm: Extra Trees Regressor
""")

st.warning(
    "The dataset is relatively small. Predictions for alloys "
    "outside its training distribution may be unreliable."
)

st.caption("AlloyLens | Materials Science × Machine Learning")
