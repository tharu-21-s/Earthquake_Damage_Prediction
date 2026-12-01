# Earthquake Damage Prediction

## Project Overview
Earthquake Damage Prediction is a Machine Learning project that predicts the level of building damage caused by earthquakes using structural and geographical building features.

The project includes data preprocessing, feature engineering, model training, evaluation, and an interactive Streamlit web application for making predictions.

## Problem Statement
Earthquakes can cause severe damage to buildings and infrastructure. Identifying buildings that are more likely to suffer severe damage can help support disaster management, risk assessment, and preparedness.

This project uses machine learning to classify buildings into damage categories based on their characteristics.

## Objectives
- Analyze earthquake building damage data.
- Perform data preprocessing and feature engineering.
- Train and compare multiple machine learning models.
- Evaluate models using suitable classification metrics.
- Build an interactive application for damage prediction.

## Dataset
The dataset contains building-related information and earthquake damage labels.

- Training records: 260,601 buildings
- Input features: 38 features
- Target variable: `damage_grade`

### Damage Categories
- Grade 1 – Low damage
- Grade 2 – Medium damage
- Grade 3 – High damage

## Machine Learning Workflow

1. Data collection
2. Exploratory Data Analysis (EDA)
3. Data preprocessing
4. Feature engineering
5. Train-validation split
6. Model training
7. Model evaluation
8. Model selection
9. Prediction application development

## Models Used
The following models were experimented with:

- Dummy Classifier (Baseline)
- Random Forest
- Extra Trees Classifier
- Balanced Random Forest
- Gradient Boosting
- XGBoost
- Hyperparameter-tuned XGBoost

## Model Evaluation
Models were evaluated using:

- Accuracy
- Precision
- Recall
- Macro F1-Score
- Confusion Matrix
- Cross-validation

The final model was selected based on performance comparison and evaluation results.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| XGBoost | Gradient boosting |
| Matplotlib | Visualization |
| Seaborn | Data visualization |
| Streamlit | Web application |
| Joblib | Model serialization |
| Jupyter Notebook | Experimentation |

## Project Structure

```text
Earthquake_Damage_Prediction/
│
├── app/
│   └── app.py
│
├── data/
│   └── raw/
│
├── models/
│   ├── earthquake_damage_model.pkl
│   ├── feature_engineering.pkl
│   ├── model_metadata.json
│   ├── preprocessor.pkl
│   └── target_encoder.pkl
│
├── notebooks/
│   └── Earthquake_Damage_Prediction.ipynb
│
├── outputs/
│   ├── metrics/
│   └── predictions/
│
├── reports/
│
├── src/
│   ├── data_preprocessing.py
│   ├── evaluate.py
│   ├── feature_engineering.py
│   ├── predict.py
│   └── train.py
│
├── requirements.txt
├── README.md
└── .gitignore