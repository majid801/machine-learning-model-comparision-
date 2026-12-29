# Step-by-Step Workflow

Picture: `OUTPUTS/images/ml_workflow.png`

| Step | What happens | Why |
|---|---|---|
| 1. Load dataset | `load_data()` reads 569 records and saves the CSV | We need solved examples |
| 2. Prepare data | Checks missing values (0 found) | Most algorithms cannot handle blanks |
| 3. Separate X and y | X = 30 features, y = diagnosis (1 = malignant) | The model learns y from X |
| 4. Split 80/20 | 455 training, 114 test, stratified, `random_state=42` | Test on records never used in training |
| 5. Preprocessing | Median imputer in every pipeline; scaler for Logistic Regression and SVM | See below |
| 6. Create models | `get_models()` builds five pipelines | Same data, fair comparison |
| 7. Cross-validation | 5 folds on training data | Reliable estimate without touching the test set |
| 8. Training | Each pipeline is fitted on all 455 training records | Use all training data for the final model |
| 9. Evaluation | Accuracy, precision, recall, F1, ROC-AUC on 114 test records | Measure different kinds of success |
| 10. Comparison | Results table sorted by CV F1 | Rank fairly |
| 11. Selection | Top CV F1 wins: Logistic Regression | Test set stays unbiased |
| 12. Charts | Five PNG files | Easy to see and explain |
| 13. Reports | CSV, JSON and Markdown files | Keep a record |
| 14. Final output | Summary and "PROJECT COMPLETED SUCCESSFULLY" | Confirms the run finished |

The code computes each model's test scores while it loops, for the report. The winner is chosen only by the `cv_f1` column.

## Preprocessing
- **Missing values:** there are none today. The median imputer is a safety step if new data has blanks.
- **Scaling:** `area` is in the hundreds or thousands while `smoothness` is around 0.1. StandardScaler changes each feature to mean 0 and spread 1 so big numbers do not dominate. Trees compare one feature at a time, so they do not need it.
- **Data leakage** means information from test or validation data sneaking into training. A `Pipeline` prevents it: the imputer and scaler learn their median, mean and spread from the training part only, then apply them to the other part.

## Why split 80/20?
If we test on the training records, a model that memorised them looks perfect. 80% gives enough data to learn and 20% gives a reasonable test. It is a common convention, not a law. **Stratified** keeps the malignant share near 37% in both parts (170 of 455 and 42 of 114).

## Cross-validation
The training data is cut into 5 equal parts (folds). Train on 4, validate on 1, repeat 5 times so each fold is used for validation once, then average. `StratifiedKFold` keeps the class ratio in every fold. One split can be lucky or unlucky; an average of five is steadier.

Picture: `OUTPUTS/images/cross_validation.png`

## Training, cross-validation and test performance
- **Training:** score on data the model learned from. Usually the highest.
- **Cross-validation:** score on folds held back from training data. Used to choose.
- **Test:** score on the 114 records kept aside. Used to report.
