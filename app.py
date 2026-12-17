
import streamlit as st
import pandas as pd
import joblib

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="AlloyLens | Steel Predictor",
    page_icon="🔬",
    layout="wide"
)

model = joblib.load("alloylens_model.pkl")
features = joblib.load("alloylens_features.pkl")

# =====================================
# 2. SAMPLE COMPOSITION
# =====================================

sample = {
    "Fe": 75.0, "C": 5.0, "Mn": 5.0, "Si": 3.0,
    "Cr": 4.0, "Ni": 3.0, "Mo": 1.0, "V": 1.0,
    "Nb": 0.0, "Co": 0.0, "Al": 1.0, "Ti": 1.0,
    "N": 0.0, "W": 1.0
}

# =====================================
# 3. HEADER
# =====================================

st.title("🔬 AlloyLens")

st.markdown("### Steel Yield Strength Prediction")

st.write(
    "An interactive machine learning tool for estimating "
    "steel alloy yield strength from elemental composition."
)

st.divider()

# =====================================
# 4. MODEL PERFORMANCE
# =====================================

st.header("Model Performance")

with st.container(border=True):
    c1, c2, c3 = st.columns(3)

    c1.metric("Test MAE", "69.74 MPa")
    c2.metric("Test RMSE", "94.82 MPa")
    c3.metric("Test R²", "0.870")

    st.caption(
        "Held-out test set results (20% of the dataset)."
    )

    st.caption(
        "Five-fold training cross-validation: "
        "MAE = 85.18 ± 13.29 MPa | "
        "R² = 0.845 ± 0.081."
    )

st.divider()

# =====================================
# 5. COMPOSITION INPUT
# =====================================

st.header("1. Alloy Composition")

st.write(
    "Enter the atomic percentage of each element. "
    "All values must add up to 100%."
)

with st.container(border=True):

    if st.button("Load demonstration composition"):
        for element in features:
            st.session_state[element] = sample[element]

    composition = {}

    columns = st.columns(3)

    for i, element in enumerate(features):
        with columns[i % 3]:
            composition[element] = st.number_input(
                f"{element} (atomic %)",
                min_value=0.0,
                max_value=100.0,
                value=0.0,
                step=0.1,
                key=element
            )

    total = sum(composition.values())

    st.divider()

    c1, c2 = st.columns(2)

    c1.metric("Total Composition", f"{total:.2f}%")

    if abs(total - 100.0) < 0.01:
        c2.success("Composition valid")
    else:
        c2.warning("Total must equal 100%")

    st.caption(
        "The demonstration composition is an illustrative "
        "software test input, not a validated steel recipe."
    )

# =====================================
# 6. PREDICTION
# =====================================

st.header("2. Strength Prediction")

if st.button(
    "Predict Yield Strength",
    type="primary",
    use_container_width=True
):

    if abs(total - 100.0) > 0.01:
        st.error("Please make the composition total exactly 100%.")

    else:
        input_data = pd.DataFrame(
            [[composition[e] / 100 for e in features]],
            columns=features
        )

        prediction = model.predict(input_data)[0]

        st.session_state["prediction"] = prediction
        st.session_state["last_composition"] = composition.copy()

if "prediction" in st.session_state:

    with st.container(border=True):

        st.success("Prediction completed")

        st.metric(
            "Predicted Yield Strength",
            f"{st.session_state['prediction']:.2f} MPa"
        )

        st.caption(
            "This is a machine learning estimate based on "
            "elemental composition. Actual strength also depends "
            "on processing, heat treatment and microstructure."
        )

        st.subheader("Composition Distribution")

        chart_data = pd.DataFrame({
            "Element": features,
            "Atomic Percentage": [
                st.session_state["last_composition"][e]
                for e in features
            ]
        }).set_index("Element")

        st.bar_chart(chart_data)

st.divider()

# =====================================
# 7. FEATURE IMPORTANCE
# =====================================

st.header("3. Model Feature Importance")

st.write(
    "Which elemental features does the trained model "
    "rely on most when making predictions?"
)

with st.container(border=True):

    importance = pd.DataFrame({
        "Element": features,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    st.bar_chart(
        importance.set_index("Element")
    )

    st.caption(
        "Feature importance indicates predictive reliance, "
        "not proof of physical causation."
    )

st.divider()

# =====================================
# 8. PROJECT INFORMATION
# =====================================

st.header("About AlloyLens")

with st.container(border=True):

    st.markdown("""
    **AlloyLens** is a materials science and machine learning project.

    | Property | Details |
    |---|---|
    | Dataset | Matbench Steels |
    | Dataset size | 312 samples |
    | Algorithm | Extra Trees Regressor |
    | Input features | 14 elemental atomic fractions |
    | Prediction target | Yield strength (MPa) |
    """)

    st.write(
        "The model uses elemental composition to estimate "
        "the yield strength of steel alloys."
    )

st.warning(
    "The dataset is relatively small. Predictions outside "
    "the training data distribution may be unreliable. "
    "The model does not account for processing or microstructure."
)

st.caption("AlloyLens | Materials Science × Machine Learning")
