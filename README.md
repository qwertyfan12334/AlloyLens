# AlloyLens
### Predicting Steel Yield Strength from Chemical Composition

AlloyLens is a machine learning project that estimates the yield strength of steel alloys from their elemental composition. It uses composition data from the **Matbench Steels** dataset and an **Extra Trees Regressor** model, presented through an interactive Streamlit application.

**[Launch AlloyLens](https://alloylens-76qhwahvzvz7a69tdstf4a.streamlit.app)**

---

## Project Overview

Yield strength is an important mechanical property of engineering materials. AlloyLens explores how machine learning can identify patterns between steel composition and yield strength.

Users can enter the atomic percentage of different elements and receive an estimated yield strength in MPa, along with visualizations of the input composition and model feature importance.

## Dataset

- **Dataset:** Matbench Steels
- **Samples:** 312 steel compositions
- **Input features:** 14 elemental composition features
- **Target:** Yield strength (MPa)

The chemical formulas were parsed using `pymatgen` and converted into atomic fractions.

The elements used as model features are:

`Fe, C, Mn, Si, Cr, Ni, Mo, V, Nb, Co, Al, Ti, N, W`

## Application Screenshots

### Main Dashboard
![AlloyLens Dashboard](screenshots/01-homepage.png)

### Composition Input
![Elemental Composition Input](screenshots/02-composition-input.png)

### Yield Strength Prediction
![AlloyLens Prediction Results](screenshots/03-prediction.png)

### About
![About AlloyLens](screenshots/04-about.png)

## Methodology

The project follows this workflow:

1. Load the Matbench Steels dataset using `matminer`.
2. Parse chemical formulas using `pymatgen`.
3. Convert compositions into numerical atomic-fraction features.
4. Split the dataset into training and testing sets (80/20).
5. Train and compare multiple regression models.
6. Evaluate performance using MAE, RMSE and R².
7. Perform 5-fold cross-validation on the training data.
8. Save the trained model using `joblib`.
9. Build an interactive prediction interface using Streamlit.

### Models Compared

- Linear Regression
- Random Forest Regressor
- Extra Trees Regressor

## Model Performance

Results on the held-out test set:

| Model | MAE (MPa) | RMSE (MPa) | R² |
|---|---:|---:|---:|
| Linear Regression | 160.41 | 288.58 | -0.208 |
| Random Forest | 82.22 | 114.76 | 0.809 |
| **Extra Trees** | **69.74** | **94.82** | **0.870** |

Extra Trees performed best on this test split and was selected for the application.

### Cross-Validation

5-fold cross-validation on the training data for Extra Trees:

- **MAE:** 85.18 ± 13.29 MPa
- **R²:** 0.845 ± 0.081

The test-set results come from one particular train/test split. Cross-validation provides an additional estimate of performance, but neither result guarantees performance on unseen alloy families.

## Feature Importance

The Extra Trees model's five most important features by its built-in feature-importance measure were:

| Element | Importance |
|---|---:|
| Ti | 0.278 |
| Si | 0.137 |
| C | 0.093 |
| Cr | 0.087 |
| Mn | 0.075 |

These values describe how much the fitted model relies on features when making predictions. They do not establish causal relationships between individual elements and yield strength.

## Streamlit Application

The application allows users to:

- Enter elemental composition in atomic percentages.
- Check that the composition totals 100%.
- Predict yield strength in MPa.
- View a composition chart.
- Explore model feature importance.
- Review model performance metrics and limitations.

**Input note:** The application accepts atomic percentages. These are converted into atomic fractions before being passed to the model.

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matminer
- Pymatgen
- Joblib
- Streamlit
- Google Colab

## Run Locally

Clone the repository:

```bash
git clone https://github.com/qwertyfan12334/AlloyLens.git
cd AlloyLens
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Repository Structure

```text
AlloyLens/
├── app.py
├── alloylens_model.pkl
├── alloylens_features.pkl
├── requirements.txt
└── README.md
```

## Limitations and Future Improvements

- The dataset contains only 312 samples, limiting the amount of data available for training.
- Predictions are based on chemical composition alone.
- Heat treatment, processing conditions, grain size and microstructure are not included as model inputs.
- Predictions may be unreliable for compositions outside the dataset's represented range.
- Feature importance indicates model reliance, not physical causation.
- Further validation on independent datasets would be necessary before practical engineering use.

Potential future improvements include expanding the dataset, incorporating processing and microstructure information, testing additional regression algorithms, and performing more robust external validation.

---

**Disclaimer:** AlloyLens is an educational machine learning project. Its predictions are estimates and should not be used as substitutes for experimental testing or validated engineering material specifications.


