
import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# 1. Load model and features
# -----------------------------

model = joblib.load("alloylens_model.pkl")
features = joblib.load("alloylens_features.pkl")

# -----------------------------
# 2. Sample composition
# -----------------------------

sample_composition = {
    "Fe": 75.0,
    "C": 5.0,
    "Mn": 5.0,
    "Si": 3.0,
    "Cr": 4.0,
    "Ni": 3.0,
    "Mo": 1.0,
    "V": 1.0,
    "Nb": 0.0,
    "Co": 0.0,
    "Al": 1.0,
    "Ti": 1.0,
    "N": 0.0,
    "W": 1.0
}

# -----------------------------
# 3. Page configuration
# -----------------------------

st.set_page_config(
    page_title="AlloyLens | Steel Strength Predictor",
    page_icon="🔬",
    layout="wide"
)

# -----------------------------
# 4. Custom styling
# -----------------------------

# -----------------------------
# 4. Custom styling
# -----------------------------

st.markdown("""
<style>

/* Force the main application background */
html, body, #root,
[data-testid="stApp"],
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
    background-color: #DCE3EF !important;
    color: #18213A !important;
}

/* Hide unnecessary header background */
[data-testid="stHeader"] {
    background-color: #DCE3EF !important;
}

/* Main content width and spacing */
.block-container {
    max-width: 1200px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* Title */
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #14213D;
    margin-bottom: 0;
}

/* Subtitle */
.subtitle {
    color: #64748B;
    font-size: 17px;
    margin-bottom: 25px;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #CDD5E3;
}

/* Number inputs */
div[data-testid="stNumberInput"] input {
    background-color: #FFFFFF !important;
    color: #18213A !important;
    border: 1px solid #CDD5E3 !important;
    border-radius: 8px;
}

/* Headings */
h1, h2, h3 {
    color: #14213D !important;
}

/* Buttons */
.stButton button {
    background-color: #6558D3;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}

/* Dividers */
hr {
    border-color: #CDD5E3;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------
# 5. Header
# -----------------------------

st.markdown(
    '<div class="main-title">🔬 AlloyLens</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning-Based Steel Yield Strength Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Explore how elemental composition relates to the "
    "predicted yield strength of steel alloys."
)

# -----------------------------
# 6. Model performance
# -----------------------------

st.markdown("## Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("Test MAE", "69.74 MPa")
col2.metric("Test RMSE", "94.82 MPa")
col3.metric("Test R²", "0.870")

st.caption(
    "Results from the held-out test set (20% of the dataset). "
    "Five-fold cross-validation on the training set gave "
    "an average MAE of 85.18 MPa and average R² of 0.845."
)

st.divider()

# -----------------------------
# 7. Composition inputs
# -----------------------------

st.markdown("## 1. Enter Alloy Composition")

st.write(
    "Enter the atomic percentage of each element. "
    "The total must equal 100%."
)

if st.button("Load sample composition"):
    for element, value in sample_composition.items():
        st.session_state[element] = value

columns = st.columns(4)

composition = {}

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

st.write(f"**Total composition: {total:.2f}%**")

if abs(total - 100.0) < 0.01:
    st.success("Composition total is valid.")
else:
    st.warning("Your composition must add up to 100%.")

# -----------------------------
# 8. Prediction
# -----------------------------

if st.button("Predict Yield Strength", type="primary"):

    if abs(total - 100.0) > 0.01:
        st.error("Please make the total composition equal 100%.")

    else:
        input_data = pd.DataFrame(
            [[composition[element] / 100 for element in features]],
            columns=features
        )

        prediction = model.predict(input_data)[0]

        st.divider()
        st.markdown("## 2. Prediction Result")

        st.metric(
            label="Predicted Yield Strength",
            value=f"{prediction:.2f} MPa"
        )

        st.success("Prediction completed successfully!")

        st.caption(
            "This is a machine learning estimate based on "
            "elemental composition. Actual yield strength also "
            "depends on processing, heat treatment and microstructure."
        )

        st.markdown("### Your entered composition")

        composition_chart = pd.DataFrame({
            "Element": features,
            "Atomic percentage": [
                composition[element] for element in features
            ]
        })

        st.bar_chart(
            composition_chart.set_index("Element")
        )

# -----------------------------
# 9. Feature importance
# -----------------------------

st.divider()

st.markdown("## 3. What Influences the Model?")

st.write(
    "The chart below shows how much the Extra Trees model "
    "relies on each elemental feature when making predictions."
)

importance_df = pd.DataFrame({
    "Element": features,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

st.bar_chart(
    importance_df.set_index("Element")
)

st.caption(
    "Feature importance represents predictive reliance, "
    "not proof that an element directly causes a change "
    "in yield strength."
)

# -----------------------------
# 10. About the project
# -----------------------------

st.divider()

st.markdown("## About AlloyLens")

st.write("""
AlloyLens is a machine learning project that predicts the
yield strength of steel alloys using their elemental composition.

The project uses the Matbench steels dataset and an
Extra Trees Regression model.

**Model:** Extra Trees Regressor

**Input features:** 14 elemental atomic fractions

**Target:** Yield strength (MPa)

**Dataset size:** 312 steel samples
""")

st.warning(
    "The dataset is relatively small. Predictions should be "
    "treated as estimates, particularly for compositions "
    "outside the dataset's training distribution."
)

st.caption("AlloyLens | Materials Science + Machine Learning")
