# Evaluation Metrics

**Positive class = malignant.**

## The four outcomes
| Term | Meaning | Our test count |
|---|---|---|
| True Positive (TP) | Malignant, predicted malignant | 39 |
| True Negative (TN) | Benign, predicted benign | 71 |
| False Positive (FP) | Benign, predicted malignant (false alarm) | 1 |
| False Negative (FN) | Malignant, predicted benign (missed cancer) | 3 |

## Confusion matrix (selected model)
| | Predicted benign | Predicted malignant |
|---|---|---|
| **Actual benign** | 71 (TN) | 1 (FP) |
| **Actual malignant** | 3 (FN) | 39 (TP) |

A false negative is the more serious mistake here, because a patient with cancer may not get treatment.

## Metrics with our numbers
**Accuracy** = correct / all = (39 + 71) / 114 = **0.9649**. How often the model is right.

**Precision** = TP / (TP + FP) = 39 / 40 = **0.9750**. When it says malignant, how often is it correct?

**Recall** = TP / (TP + FN) = 39 / 42 = **0.9286**. Of all real malignant cases, how many did it catch?

**F1-score** = 2 x P x R / (P + R) = 2 x 0.975 x 0.9286 / 1.9036 = **0.9512**. One number balancing precision and recall. It is low if either is low.

**ROC-AUC** = **0.9960**. Pick one random malignant and one random benign record: this is the chance the model gives the malignant one a higher score. 1.0 is perfect, 0.5 is guessing. It looks at all thresholds, not only 0.5.

## Why more than one metric?
Imagine a lazy model that always says "benign" on our test set. Accuracy = 72 / 114 = 63%, but recall = 0 because it catches no cancer. Accuracy alone hides this.

## Why select by F1?
It considers both missed cancers and false alarms. In a real screening tool you might give recall more weight.
