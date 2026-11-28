import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# paths are built from this file's location, so the app works from any folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]

# in the dataset, a 0 in these columns means "not measured"
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

MODEL_FILES = {
    "Logistic Regression": "logistic_regression_model.pkl",
    "Random Forest": "random_forest_model.pkl",
    "Gradient Boosting": "gradient_boosting_model.pkl",
    "SVM": "svm_model.pkl",
}

st.set_page_config(page_title="Diabetes Prediction", page_icon="⚕️", layout="centered")


@st.cache_resource
def load_models():
    # each file is a full pipeline: imputer + scaler + model
    return {name: joblib.load(os.path.join(MODEL_DIR, file))
            for name, file in MODEL_FILES.items()}


models = load_models()

st.title("⚕️ Diabetes Prediction")
st.write("A learning project with four machine learning models. "
         "It is not a medical tool and should not be used for real health decisions.")

st.divider()

st.subheader("Patient information")
st.caption("If a measurement is unknown, enter 0 for Glucose, Blood Pressure, "
           "Skin Thickness, Insulin or BMI. It will be treated as missing.")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose", 0, 200, 100)
    blood_pressure = st.number_input("Blood Pressure", 0, 150, 70)
    skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)

with col2:
    insulin = st.number_input("Insulin", 0, 900, 80)
    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
    age = st.number_input("Age", 1, 100, 30)

# the models were trained with NaN instead of 0, so I convert here too
user_data = pd.DataFrame(
    [[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]],
    columns=FEATURES,
)
user_data[ZERO_AS_MISSING] = user_data[ZERO_AS_MISSING].replace(0, np.nan)

st.divider()

if st.button("Predict"):
    st.subheader("Results")
    st.caption("Models are sorted by confidence, the most confident one first. "
               "A confident model can still be wrong.")

    results = []
    for name, model in models.items():
        prob_diabetic = model.predict_proba(user_data)[0][1]
        is_diabetic = prob_diabetic >= 0.5
        # confidence = probability of the class the model chose
        confidence = prob_diabetic if is_diabetic else 1 - prob_diabetic
        results.append((name, is_diabetic, confidence))

    results.sort(key=lambda r: r[2], reverse=True)

    for name, is_diabetic, confidence in results:
        if is_diabetic:
            st.error(f"🔴 {name}: Diabetic")
        else:
            st.success(f"🟢 {name}: Not diabetic")
        st.info(f"Confidence: {confidence * 100:.2f}%")
        st.markdown("---")
