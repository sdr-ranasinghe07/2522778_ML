# 2522778_ML – Telco Customer Churn Prediction

**Module:** CM2604 Machine Learning

**Student:** Sayuni Ranasinghe

**RGU ID:** 2522778 | **IIT ID:** 20250417

## Overview
This project predicts whether a telecom customer will **churn** (cancel their service) using the
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset
(7,043 customers, 21 columns). It is a binary classification problem, and the classes are imbalanced
(73.5% No Churn, 26.5% Churn).

## What the notebook covers
1. **Exploratory Data Analysis** – missing values, duplicates, class distribution, feature distributions, churn rate by feature, correlation heatmap
2. **Data Preprocessing** – filling missing `TotalCharges`, label encoding and one-hot encoding, stratified 80/20 train/test split, standard scaling
3. **Models** – K-Nearest Neighbours, Logistic Regression, Random Forest
4. **Experiments** – default settings vs hyperparameter tuning with `GridSearchCV` (5-fold CV, F1 scoring, `class_weight="balanced"`)
5. **Evaluation** – accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices, ROC curves, feature importance

## Results (test set, churn class)

| Model | Setting | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| KNN | Default | 0.747 | 0.525 | 0.500 | 0.512 | 0.772 |
| Logistic Regression | Default | 0.807 | 0.658 | 0.567 | 0.609 | 0.842 |
| Random Forest | Default | 0.784 | 0.621 | 0.481 | 0.542 | 0.823 |
| KNN | Tuned | 0.781 | 0.588 | 0.588 | 0.588 | 0.827 |
| Logistic Regression | Tuned | 0.740 | 0.507 | 0.786 | 0.616 | 0.841 |
| **Random Forest** | **Tuned** | **0.764** | **0.538** | **0.775** | **0.635** | **0.845** |

**Best parameters:**
- KNN: k = 33, Manhattan distance (p = 1), uniform weights
- Logistic Regression: C = 1, class_weight = balanced
- Random Forest: 100 trees, max_depth = 10, min_samples_leaf = 10, class_weight = balanced

The **tuned Random Forest** gave the best overall performance (highest F1 and ROC-AUC). Tuning with class
weighting raised churn recall from about 0.5 to nearly 0.8, and limiting tree depth removed the Random Forest
overfitting (train 80.0% vs test 76.4% accuracy, compared with 99.8% vs 78.4% before).

## How to run
1. Clone this repository.
2. Make sure `WA_Fn-UseC_-Telco-Customer-Churn.csv` is in the same folder as the notebook.
3. Install the libraries: `pip install pandas numpy matplotlib seaborn scikit-learn`
4. Open `2522778_ML.ipynb` in Jupyter Notebook or Google Colab and run all cells.

## Files
- `2522778_ML.ipynb` – main notebook (EDA, preprocessing, models, tuning, evaluation)
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` – dataset
- `README.md` – this file
