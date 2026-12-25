# Model Selection Summary

- Dataset: Wisconsin Diagnostic Breast Cancer.
- Target: malignant or benign.
- Validation: 5-fold stratified cross-validation on training data.
- Holdout: stratified 80/20 split.
- Selected model: **Logistic Regression** (highest test F1 in this experiment).
- Test accuracy: 0.9825; precision: 0.9861; recall: 0.9861; F1: 0.9861; ROC-AUC: 0.9954.

## Overfitting and underfitting

Compare training accuracy, cross-validation accuracy and generalization gap in model_comparison.csv. A large positive gap may indicate overfitting; similarly low training and validation scores may indicate underfitting. Review the learning curve as an additional diagnostic.

## Model comparison

```
                 model  cv_accuracy_mean  cv_accuracy_std  cv_f1_mean  cv_roc_auc_mean  train_accuracy_cv_mean  test_accuracy  test_precision  test_recall  test_f1  test_roc_auc  generalization_gap
   Logistic Regression            0.9780           0.0098      0.9825           0.9959                  0.9890         0.9825          0.9861       0.9861   0.9861        0.9954              0.0110
Support Vector Machine            0.9692           0.0146      0.9756           0.9956                  0.9852         0.9825          0.9861       0.9861   0.9861        0.9950              0.0159
     Gradient Boosting            0.9516           0.0149      0.9614           0.9920                  1.0000         0.9561          0.9467       0.9861   0.9660        0.9907              0.0484
         Random Forest            0.9582           0.0146      0.9666           0.9905                  0.9934         0.9561          0.9589       0.9722   0.9655        0.9944              0.0352
         Decision Tree            0.9385           0.0192      0.9506           0.9624                  0.9791         0.9035          0.9420       0.9028   0.9220        0.9358              0.0407
```

## Caution

This is an educational classification exercise, not a medical diagnostic tool. Real clinical use requires independent validation, calibration, threshold analysis and expert oversight.
