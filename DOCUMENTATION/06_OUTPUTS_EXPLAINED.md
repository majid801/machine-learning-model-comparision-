# Outputs Explained

## Charts (OUTPUTS/charts)
**class_distribution.png**: bar chart of 357 benign and 212 malignant. Made to check class balance. Read the bar heights. We learn the data is moderately imbalanced, so we use stratified splitting and more than accuracy.

**model_comparison.png**: four bars per model (CV F1, test accuracy, test F1, test ROC-AUC). Models are in selection order, left to right. The blue bar decides the winner. The axis starts at 0.80, so gaps look bigger than they are. We learn that four models are close and the single Decision Tree is weaker.

**best_model_confusion_matrix.png**: 2 x 2 grid for Logistic Regression on the test set. The diagonal (71, 39) is correct; the others (1, 3) are errors. We learn which kind of mistake happens more: missed malignant cases.

**roc_curves.png**: one line per model. The x-axis is the false positive rate, the y-axis the true positive rate (recall). A line closer to the top-left corner is better. The dashed line is random guessing. The legend rounds to 2 decimals, so "1.00" means about 0.996, not perfect.

**best_model_learning_curve.png**: F1 as training records grow from 72 to 364 (the most available inside one cross-validation round). Training F1 stays near 0.98; cross-validation F1 rises from 0.954 to about 0.964 to 0.967. The small gap suggests little overfitting, and both scores are high, so no clear underfitting.

## Reports (OUTPUTS/reports)
| File | Contains | How to read it |
|---|---|---|
| model_comparison.csv | All scores for all models | One row per model, best first. `cv_` = cross-validation, `test_` = test set. `train_f1` far above `cv_f1` hints at overfitting |
| classification_report.json | Precision, recall, F1 and support for each class (selected model) | `support` is the number of real records of that class |
| experiment_metadata.json | Dataset sizes, seed, selection rule, winner, confusion matrix | Use it to prove how the result was produced |
| model_selection_summary.md | Short readable result | Open in VS Code and press Ctrl+Shift+V |
| output_inventory.json | List of generated files | Check nothing is missing |

## Dataset file
**data/breast_cancer_wisconsin.csv**: 30 feature columns and a `diagnosis` column with the words malignant or benign.

## How is the final output produced?
Data → split → cross-validate five models → pick highest CV F1 → that model predicts the 114 test records → compare predictions with true labels → metrics, charts and reports.

## Educational images (OUTPUTS/images)
Workflow, train-test split, cross-validation, model selection and single-record classification diagrams. They are prepared diagrams for explaining the project, not created by `main.py`.
