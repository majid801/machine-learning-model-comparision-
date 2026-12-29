# Project Overview

## 1. Introduction
This project teaches a computer to tell whether a breast tumour sample is **malignant** (cancer) or **benign** (not cancer). We train five classification algorithms on the same data, compare them fairly and pick one.

## 2. Objective
Find which of five algorithms works best on this dataset, using a rule that is decided before looking at the test results.

## 3. Problem statement
Given 30 measurements taken from cell nuclei in a breast mass, predict the class: malignant or benign.

## 4. What is Machine Learning?
In normal programming, we write the rules. In Machine Learning, we give the computer examples with correct answers and it finds the rules itself.

Example: instead of writing "if radius is above 15 then malignant", we show 455 solved cases and the algorithm works out which measurements matter.

## 5. What is classification?
Classification means putting an item into one of a fixed set of groups. An email is spam or not spam. A tumour is malignant or benign.

## 6. Why is this a classification problem?
The answer is a category, not a number. There are two categories, so it is **binary classification**. (Predicting a house price would be regression.)

## 7. Dataset
Wisconsin Diagnostic Breast Cancer dataset. It ships with scikit-learn, so no download is needed. The project saves a copy to `data/breast_cancer_wisconsin.csv`.

| Item | Value |
|---|---|
| Records | 569 |
| Features | 30 numbers |
| Malignant | 212 (37%) |
| Benign | 357 (63%) |
| Missing values | 0 |

- **A record** is one row: the measurements of one patient's sample, taken from a digital image of a needle biopsy (fine needle aspirate).
- **Malignant** means cancerous. It can grow into nearby tissue and spread.
- **Benign** means not cancerous. It does not spread.

It suits classification because every record has a known correct label, all features are numbers, and it is small enough to train on any laptop.

## 8. Features and target
**Features (X)** are the inputs. Ten properties are measured for each cell nucleus: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension. For each property we have the *mean*, the *error* (standard error) and the *worst* (average of the three largest values). That gives 10 x 3 = 30 features.

**Target (y)** is the output: `diagnosis`. In the code, 1 = malignant and 0 = benign. Malignant is the **positive class** because it is the case we want to catch. (scikit-learn stores it the other way round, so `load_data()` flips it.)

## 9. Technologies
Python 3.11, NumPy (numbers), pandas (tables), scikit-learn (algorithms and metrics), Matplotlib and Seaborn (charts), unittest (tests).

## 10. Results
| Model | CV F1 |
|---|---|
| Logistic Regression (selected) | 0.9640 |
| Support Vector Machine | 0.9610 |
| Gradient Boosting | 0.9553 |
| Random Forest | 0.9434 |
| Decision Tree | 0.8971 |

On the 114 test records, the selected model got 110 right (accuracy 96.49%). It missed 3 malignant cases and gave 1 false alarm.

## 11. Real-world applications of classification
Spam filtering, loan approval, fraud detection, disease screening support and quality checks in factories.

**Limit:** this is a student project. It is not a medical tool. Real medical use needs testing on new hospital data and review by doctors.
