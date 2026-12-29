# Model Selection Summary

Selected model: **Logistic Regression**

Rule: highest mean F1 in 5-fold cross-validation on the training data. The test set was not used to choose.

| Model | CV F1 | Test accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.9640 | 0.9649 | 0.9512 | 0.9960 |
| Support Vector Machine | 0.9610 | 0.9737 | 0.9630 | 0.9947 |
| Gradient Boosting | 0.9553 | 0.9649 | 0.9500 | 0.9947 |
| Random Forest | 0.9434 | 0.9649 | 0.9500 | 0.9954 |
| Decision Tree | 0.8971 | 0.8772 | 0.8158 | 0.9654 |

This is a student project, not a medical diagnostic tool.
