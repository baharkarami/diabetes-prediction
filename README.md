# Diabetes Prediction

A machine learning project on the Pima Indians Diabetes Dataset. I explore the data, clean it, compare four classifiers with cross-validation, choose a decision threshold, and put the models in a small Streamlit app.

This is a learning project. It is not a medical tool and should not be used for real health decisions.

**Live demo:** https://huggingface.co/spaces/baharkarami/diabetes-prediction

<p align="center">
  <img src="images/app-1.png" width="750" alt="Screenshot of the Streamlit app (inputs section)"/>
  <img src="images/app-2.png" width="750" alt="Screenshot of the Streamlit app (result section)"/>
</p>

---

## What I wanted to get right

My first version of this project had a few problems: the missing values were filled before the train/test split (a small data leak), I compared models on a single split, and I never compared anything with a simple baseline. This version fixes that:

- Filling missing values and scaling happen inside a scikit-learn `Pipeline`, so they are learned from the training data only.
- Models are compared with repeated 5-fold cross-validation instead of one lucky split.
- Everything is compared with a baseline that always predicts "non-diabetic".
- I look at recall, precision, specificity and ROC-AUC, not just accuracy.
- The test set is used once, at the very end.
- The decision threshold is chosen on training data, not on the test set.

---

## Dataset

[Pima Indians Diabetes Dataset]: 768 patients, 8 numeric features, and a target called `Outcome` (0 = not diabetic, 1 = diabetic). About 65% of the patients are non-diabetic.

Features: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age.

One thing to know about this dataset: in Glucose, BloodPressure, SkinThickness, Insulin and BMI, a value of 0 is impossible, so it really means the value was not measured. I turn these zeros into missing values and fill them with the training median inside the pipeline. SkinThickness (227 zeros) and Insulin (374 zeros) are affected the most.

---

## How it works

1. EDA: class balance, impossible zeros, distributions, correlations.
2. Split: 80% train (614 patients) and 20% test (154 patients), stratified.
3. Pipeline: median imputation, standardization, then the model.
4. Models: Logistic Regression, Random Forest, Gradient Boosting and SVM, plus the baseline. I also tried XGBoost, but it was not better than the scikit-learn Gradient Boosting on this small dataset, so I removed it.
5. Repeated stratified 5-fold cross-validation (3 repeats) on the training set.
6. A small grid search to tune the selected model.
7. One final evaluation on the test set.
8. A threshold chosen from out-of-fold training predictions, aiming for about 80% recall.

The full work is in `notebooks/diabetes_prediction.ipynb`.

---

## Results

### Cross-validation (training set, mean ± standard deviation over 15 folds)

- Baseline: accuracy 0.651 ± 0.002, recall 0.000, ROC-AUC 0.500
- Logistic Regression: accuracy 0.757 ± 0.028, recall 0.542 ± 0.072, F1 0.607 ± 0.054, ROC-AUC 0.832 ± 0.037
- Random Forest: accuracy 0.754 ± 0.024, recall 0.593 ± 0.072, F1 0.625 ± 0.046, ROC-AUC 0.830 ± 0.035
- Gradient Boosting: accuracy 0.751 ± 0.023, recall 0.573 ± 0.073, F1 0.615 ± 0.047, ROC-AUC 0.834 ± 0.036
- SVM: accuracy 0.742 ± 0.033, recall 0.533 ± 0.077, F1 0.588 ± 0.064, ROC-AUC 0.822 ± 0.038

The four models are very close, and the differences are smaller than the standard deviations, so I can't say that one is really better than the others. Gradient Boosting had the highest mean ROC-AUC, so the notebook selected it. Logistic Regression is practically tied and is simpler and easier to interpret.

### Selected model: Gradient Boosting

After tuning, the best parameters were `learning_rate=0.1`, `max_depth=2` and `n_estimators=100`, with a cross-validated ROC-AUC of 0.841. This number is a bit optimistic because it is the best of several tries on the same folds.

### Test set (154 patients, 54 of them diabetic)

- Threshold 0.5: accuracy 0.786, precision 0.706, recall 0.667, specificity 0.850, F1 0.686, ROC-AUC 0.830. The baseline only reaches 0.649 accuracy and 0 recall.
- Threshold 0.3: accuracy 0.740, precision 0.590, recall 0.852, specificity 0.680, F1 0.697.

Moving the threshold from 0.5 to 0.3 means I miss 8 diabetic patients instead of 18, but I also raise 32 false alarms instead of 15. Which one is better depends on what each mistake costs, so I report both. With only 154 test patients, all of these numbers are uncertain by several percentage points.

---

## The app

The app runs all four models on the values you enter and shows the results sorted by confidence, the most confident model first. Confidence here means the probability of the class that the model chose.

If you don't know a measurement, enter 0 for Glucose, Blood Pressure, Skin Thickness, Insulin or BMI. The app treats it as missing, the same way the models were trained.

The app uses a threshold of 0.5 for every model. The 0.3 threshold was only checked for the selected model, and it is saved in `models/model_metadata.json`.

---

## Limitations

- The dataset is small and comes from one specific population, so the results may not work for other groups.
- The test set is small, so the test metrics are not very precise.
- The differences between the models are within the cross-validation noise.
- The predicted probabilities are not calibrated.
- A confident model can still be wrong.
- The saved models are trained on the 80% training split, so that the reported test metrics match them exactly.

---

## Project structure

```
diabetes-prediction/
├── streamlit_app.py
├── requirements.txt
├── README.md
├── data/
│   └── diabetes.csv
├── models/
│   ├── logistic_regression_model.pkl
│   ├── random_forest_model.pkl
│   ├── gradient_boosting_model.pkl
│   ├── svm_model.pkl
│   ├── final_model.pkl
│   └── model_metadata.json
├── images/
│   └── app.png
└── notebooks/
    └── diabetes_prediction.ipynb
```

---

## Run it locally

I recommend Python 3.11 or newer.

```bash
git clone https://github.com/baharkarami/diabetes-prediction.git
cd diabetes-prediction

python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

pip install -r requirements.txt
streamlit run streamlit_app.py
```

Then open http://localhost:8501.

`requirements.txt` also includes the libraries used only by the notebook (Matplotlib, Seaborn, Jupyter), so one install covers everything.

---

## Built with

Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Joblib, Streamlit

## Author

Bahar Karami

## License

This project is for educational purposes.
