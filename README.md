# Task 3: Machine Learning Model Development and Comparison

## Objective
Train and compare multiple classification algorithms for a practical binary classification problem.

## Dataset
Wisconsin Diagnostic Breast Cancer dataset, accessed through scikit-learn's built-in dataset loader. It contains 569 records, 30 numerical features and two diagnosis classes (malignant and benign). Running the pipeline exports a CSV copy to `data/`.

## Algorithms
- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (RBF)
- Gradient Boosting

## Methodology
- Stratified 80/20 train-test split.
- Five-fold StratifiedKFold validation on the training partition.
- Imputation and scaling are placed inside model pipelines to prevent preprocessing leakage.
- Compare accuracy, precision, recall, F1-score and ROC-AUC.
- Inspect train/validation performance, generalization gap and learning curve for overfitting or underfitting.
- Select the model based on held-out test F1 for this educational comparison.

## Run on Windows
```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```
Run tests:
```cmd
python -m unittest discover -s tests -v
```

## Outputs
The `outputs/charts` folder contains model comparison, confusion matrix, ROC curves, learning curve and class distribution images. The `outputs/reports` folder contains model metrics, classification report, experiment metadata and model selection summary.

**Important:** This project is for learning only and is not a medical diagnostic tool. Clinical use requires independent validation, calibration, threshold analysis and professional oversight.
