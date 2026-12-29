# Evaluator Questions and Answers

**1. What is your project about?**
It trains five classification algorithms to predict whether a breast tumour is malignant or benign, compares them and selects one.

**2. Why did you select this project?**
It is a clear real-world problem with labelled, numeric data, good for learning a fair model comparison. (Add your own personal reason.)

**3. What is Machine Learning?**
Computers learning patterns from examples instead of following hand-written rules.

**4. What is classification?**
Predicting which category an item belongs to.

**5. Which dataset did you use?**
Wisconsin Diagnostic Breast Cancer: 569 records, 30 features, from scikit-learn.

**6. What are the features?**
Mean, error and worst values of ten cell nucleus measurements such as radius, texture and area.

**7. What is the target variable?**
Diagnosis: 1 = malignant, 0 = benign.

**8. Why five algorithms?**
They learn in different ways, so we can see which suits this data.

**9. Explain Logistic Regression.**
It adds weighted features and uses the sigmoid function to get a probability.

**10. Explain Decision Tree.**
It asks yes/no questions about features until it reaches a leaf with a class.

**11. Explain Random Forest.**
Many trees on random samples and features; their predictions are averaged.

**12. Explain SVM.**
It finds the boundary with the widest margin. The RBF kernel allows curves.

**13. Explain Gradient Boosting.**
Small trees are added one by one, each correcting the remaining error.

**14. What is train-test split?**
Training data teaches the model; test data checks it on unseen records.

**15. Why 80:20?**
Common balance between enough learning data and a useful test set. Here 455 and 114.

**16. What is cross-validation?**
Training and validating several times on different parts, then averaging.

**17. What is StratifiedKFold?**
K-fold where each fold keeps the same class ratio.

**18. Why five folds?**
A common balance of reliability and speed. Each validation fold has 91 records.

**19. What is accuracy?**
Correct predictions divided by all predictions.

**20. What is precision?**
Of predicted malignant, the share that really is malignant.

**21. What is recall?**
Of real malignant cases, the share we caught.

**22. What is F1-score?**
The harmonic mean of precision and recall.

**23. What is ROC-AUC?**
How well the model ranks malignant above benign across all thresholds.

**24. What is a confusion matrix?**
A table of TN, FP, FN and TP.

**25. How do you select the best model?**
Highest mean F1 in 5-fold cross-validation on training data.

**26. Why not use test data to select?**
Then the test score would no longer be a fair check on unseen data; it would be optimistic.

**27. What is overfitting?**
The model learns training details and noise, so it does worse on new data.

**28. What is underfitting?**
The model is too simple and does poorly even on training data.

**29. What is a Pipeline?**
Preprocessing and model joined as one object, fitted together on training data.

**30. Explain the complete execution.**
Load, split 80/20, build five pipelines, cross-validate, train, test, pick by CV F1, save charts and reports.

**31. SVM has higher test accuracy. Why not choose it?**
The rule uses cross-validation, decided before testing. Switching now would mean choosing with test data.

**32. Is Logistic Regression clearly better than SVM?**
No. CV F1 is 0.9640 vs 0.9610, smaller than the variation between folds. They are practically tied.

**33. What is data leakage and how did you avoid it?**
Test information entering training. Preprocessing is inside pipelines.

**34. Why scale features?**
So large-valued features do not dominate Logistic Regression and SVM.

**35. Why do trees not need scaling?**
They only compare one feature with a threshold.

**36. What does random_state=42 do?**
Makes random steps repeatable. The number itself has no special meaning.

**37. Which is the positive class?**
Malignant.

**38. Which mistake is worse?**
False negative: a cancer is missed. Our model had 3.

**39. How would you catch more cancers?**
Lower the 0.5 threshold, chosen using training data. This may add false alarms.

**40. Did you tune hyperparameters?**
No search was run. A next step is GridSearchCV inside the training data.

**41. Is your model ready for hospitals?**
No. It needs outside validation and expert review.

**42. Which features matter most?**
In a quick Random Forest check, worst perimeter, worst area and worst concave points. Related features share importance, so this is a rough guide.
