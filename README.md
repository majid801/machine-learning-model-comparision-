# Task 3: Machine Learning Model Comparison

Compares Logistic Regression, Decision Tree, Random Forest, SVM and Gradient Boosting on the Wisconsin Breast Cancer dataset (569 records, 30 features).

**Selection rule:** highest mean F1 in 5-fold stratified cross-validation on the 80% training data. The 20% test set is only used to report. Positive class: malignant.

**Result:** Logistic Regression (CV F1 0.9640, test accuracy 0.9649, test recall 0.9286).

## Run (Windows CMD)
```cmd
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```

## Folders
| Folder | Content |
|---|---|
| src | Machine Learning code |
| tests | Unit tests |
| data | Dataset CSV |
| DOCUMENTATION | Eight explanation files; start with 01 |
| OUTPUTS | Charts, reports, images, screenshot checklist |
| VIDEO | Walkthrough video and narration script |

Student project only. Not a medical diagnostic tool.
