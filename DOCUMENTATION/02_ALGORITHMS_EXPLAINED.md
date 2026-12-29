# Algorithms Explained

**Why five?** They learn in different ways: one draws a straight boundary (Logistic Regression), one asks questions (Decision Tree), two combine many trees (Random Forest, Gradient Boosting) and one looks for the widest gap (SVM). Comparing them shows which style fits this data. Five is a sensible choice for the task, not a rule.

---

## 1. Logistic Regression
**Definition:** a classification algorithm that turns a weighted sum of features into a probability. (The name says "regression" but it is used for classification.)

**In simple words:** every measurement gets a weight. Add them up. A big total means "probably malignant".

**Working:** score = w1x1 + w2x2 + ... + b. The sigmoid function, 1 / (1 + e^-score), squeezes the score into 0 to 1. Training adjusts the weights to make wrong, confident answers as rare as possible.

```
START
  ↓
Scale the 30 features
  ↓
Multiply each by its weight and add
  ↓
Apply the sigmoid → probability
  ↓
Probability ≥ 0.5? → malignant, else benign
  ↓
While training: compare with true label and improve the weights
  ↓
END
```
**Advantages:** simple, fast, gives probabilities, weights can be inspected.
**Limitations:** draws only a straight boundary; needs feature scaling.
**Why here:** a strong, easy baseline. It turned out to have the best CV F1.
**Output:** probability of malignant, then a class.

## 2. Decision Tree
**Definition:** a model made of yes/no questions arranged like a tree.

**In simple words:** like a game of 20 questions. "Is worst perimeter above some value?" Follow the answer until you reach a leaf.

**Working:** at each step it tries many questions and keeps the one that best separates the two classes (lowest Gini impurity, meaning the groups are less mixed).

```
START → All training records
  ↓
Find the best feature and value to split on
  ↓
Divide records into two groups
  ↓
Group still mixed, depth < 5 and enough records? 
  ├─ Yes → split again
  └─ No  → make a leaf with the majority class
  ↓
New record follows the questions to a leaf → END
```
**Advantages:** very easy to explain; no scaling needed.
**Limitations:** can overfit; small data changes can change the tree.
**Why here:** shows what one tree can do before we combine many. We limit it (`max_depth=5`, `min_samples_leaf=4`) to reduce overfitting.
**Output:** a class, and the class share in the leaf as a probability.

## 3. Random Forest
**Definition:** many decision trees that vote.

**In simple words:** ask 250 people instead of one. Each saw slightly different information.

**Working:** each tree trains on a random sample of rows (taken with repetition) and considers a random subset of features at each split. Their probabilities are averaged.

```
START → Training data
  ↓
Make 250 random samples
  ↓
Train one tree on each (random features at each split)
  ↓
New record → every tree predicts
  ↓
Average the predictions → class → END
```
**Advantages:** usually accurate; much less overfitting than one tree; reports feature importance.
**Limitations:** slower and harder to explain than one tree.
**Why here:** to test whether combining trees helps. It did: CV F1 rose from 0.8971 to 0.9434.
**Output:** probability and class.

## 4. Support Vector Machine (SVM)
**Definition:** finds the boundary that leaves the widest gap between the two classes.

**In simple words:** draw the widest possible road between malignant and benign points. The points touching the edges are the **support vectors**.

**Working:** we use the RBF kernel, which lets the boundary be curved by measuring how similar points are.

```
START → Scale the features
  ↓
Compare points using the RBF kernel
  ↓
Find the boundary with the largest margin (some mistakes allowed)
  ↓
New record → which side of the boundary?
  ↓
Class → END
```
**Advantages:** works well with many features; handles curved boundaries.
**Limitations:** needs scaling; hard to explain; slow on very large data; no direct probability by default.
**Why here:** a different idea from trees and regression. It had the highest test accuracy (97.37%) but was second in CV F1.
**Output:** class, plus distance from the boundary (used for ROC-AUC).

## 5. Gradient Boosting
**Definition:** small trees built one after another, each correcting the errors left so far.

**In simple words:** a student takes a test, studies only the mistakes, and tries again, many times.

**Working:** start with one basic guess. Measure the error. Train a small tree to predict that error. Add a small part of it to the model. Repeat 100 times.

```
START → Initial guess
  ↓
Calculate errors
  ↓
Train a small tree on the errors
  ↓
Add it (scaled by the learning rate)
  ↓
100 trees done? No → back to "Calculate errors"
  ↓ Yes
Final probability → class → END
```
**Advantages:** often very accurate; finds complex patterns.
**Limitations:** can overfit; trees cannot be built in parallel.
**Why here:** the other way of combining trees. Its training F1 is 1.0 but CV F1 is 0.9553, a sign it fits the training data more closely than it generalises.
**Output:** probability and class.

**Random Forest vs Gradient Boosting:** the forest builds trees independently and averages them. Boosting builds them in order, each fixing earlier mistakes.
