"""Train, compare and select five classifiers on the breast cancer dataset."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files without opening windows
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_validate,
                                     learning_curve, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
LABELS = ["benign", "malignant"]  # 0 = benign, 1 = malignant (positive class)


def load_data():
    """Return features X and target y, where 1 means malignant."""
    data = load_breast_cancer(as_frame=True)
    y = (data.target == 0).astype(int)  # scikit-learn stores malignant as 0
    return data.data, y.rename("diagnosis")


def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def get_models():
    """Each pipeline learns its preprocessing from training data only."""
    steps = {
        "Logistic Regression": [StandardScaler(), LogisticRegression(max_iter=3000)],
        "Decision Tree": [DecisionTreeClassifier(max_depth=5, min_samples_leaf=4, random_state=SEED)],
        "Random Forest": [RandomForestClassifier(n_estimators=250, min_samples_leaf=2, random_state=SEED)],
        "Support Vector Machine": [StandardScaler(), SVC(kernel="rbf", random_state=SEED)],
        "Gradient Boosting": [GradientBoostingClassifier(random_state=SEED)],
    }
    return {name: make_pipeline(SimpleImputer(strategy="median"), *s) for name, s in steps.items()}


def scores_of(model, X):
    """Ranking score for ROC-AUC: probability, or distance from the SVM boundary."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def compare_models(X_train, X_test, y_train, y_test, cv):
    fitted, rows = {}, []
    for number, (name, model) in enumerate(get_models().items(), 1):
        print(f"  [{number}/5] {name}: cross-validating and training...")
        folds = cross_validate(model, X_train, y_train, cv=cv, scoring=METRICS,
                               return_train_score=True)
        fitted[name] = model.fit(X_train, y_train)
        pred = model.predict(X_test)
        row = {"model": name}
        for m in METRICS:
            row[f"cv_{m}"] = folds[f"test_{m}"].mean()
        row["cv_f1_std"] = folds["test_f1"].std()
        row["train_f1"] = folds["train_f1"].mean()
        row.update(test_accuracy=accuracy_score(y_test, pred),
                   test_precision=precision_score(y_test, pred),
                   test_recall=recall_score(y_test, pred),
                   test_f1=f1_score(y_test, pred),
                   test_roc_auc=roc_auc_score(y_test, scores_of(model, X_test)))
        rows.append(row)
    # Ranked by cross-validation F1 only. Test scores never decide the winner.
    results = pd.DataFrame(rows).sort_values("cv_f1", ascending=False, ignore_index=True)
    return results, fitted


def save_chart(folder, name):
    plt.tight_layout()
    plt.savefig(folder / name, dpi=150)
    plt.close("all")


def make_charts(folder, results, fitted, best, X_train, X_test, y_train, y_test, y, cv):
    ax = results.plot.bar(x="model", y=["cv_f1", "test_accuracy", "test_f1", "test_roc_auc"],
                          figsize=(11, 6), rot=15, width=0.8)
    ax.set(title="Model Comparison (ranked by cross-validation F1)", xlabel="",
           ylabel="Score", ylim=(0.8, 1.02))
    ax.legend(["CV F1 (used to select)", "Test accuracy", "Test F1", "Test ROC-AUC"], ncol=4)
    ax.text(0, -0.17, "Note: the score axis starts at 0.80 to make small differences visible.",
            transform=ax.transAxes, fontsize=9)
    save_chart(folder, "model_comparison.png")

    plt.figure(figsize=(6, 5))
    sns.heatmap(confusion_matrix(y_test, fitted[best].predict(X_test)), annot=True, fmt="d",
                cmap="Blues", xticklabels=LABELS, yticklabels=LABELS, annot_kws={"size": 16})
    plt.title(f"Confusion Matrix (test set): {best}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    save_chart(folder, "best_model_confusion_matrix.png")

    _, ax = plt.subplots(figsize=(8, 6))
    for name, model in fitted.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], "k--", label="Random guess")
    ax.set_title("ROC Curves on Test Set (positive class: malignant)")
    ax.legend(loc="lower right")
    save_chart(folder, "roc_curves.png")

    sizes, train, valid = learning_curve(get_models()[best], X_train, y_train, cv=cv,
                                         scoring="f1", train_sizes=[0.2, 0.4, 0.6, 0.8, 1.0],
                                         shuffle=True, random_state=SEED)
    plt.figure(figsize=(8, 5))
    plt.plot(sizes, train.mean(axis=1), "o-", label="Training F1")
    plt.plot(sizes, valid.mean(axis=1), "o-", label="Cross-validation F1")
    plt.title(f"Learning Curve: {best}")
    plt.xlabel("Training records")
    plt.ylabel("F1-score")
    plt.legend()
    save_chart(folder, "best_model_learning_curve.png")

    counts = y.map(dict(enumerate(LABELS))).value_counts()
    plt.figure(figsize=(6, 5))
    bars = plt.bar(counts.index, counts.values, color=["#4c8bd6", "#e07a5f"])
    plt.bar_label(bars)
    plt.title("Diagnosis Class Distribution (569 records)")
    plt.ylabel("Number of records")
    save_chart(folder, "class_distribution.png")


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2), encoding="utf-8")


def run_pipeline(root=ROOT):
    root = Path(root)
    charts, reports, data_dir = root / "OUTPUTS/charts", root / "OUTPUTS/reports", root / "data"
    for folder in (charts, reports, data_dir):
        folder.mkdir(parents=True, exist_ok=True)

    print("\nSTEP 1: Loading dataset")
    X, y = load_data()
    csv = X.assign(diagnosis=y.map(dict(enumerate(LABELS))))
    csv.to_csv(data_dir / "breast_cancer_wisconsin.csv", index=False)
    print(f"  {len(X)} records, {X.shape[1]} features, {y.sum()} malignant, "
          f"{len(y) - y.sum()} benign, {int(X.isna().sum().sum())} missing values")

    print("\nSTEP 2: Stratified 80/20 train-test split")
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"  Training: {len(X_train)} records | Testing: {len(X_test)} records")

    print("\nSTEP 3: 5-fold cross-validation and training")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, fitted = compare_models(X_train, X_test, y_train, y_test, cv)

    print("\nSTEP 4: Model comparison")
    shown = ["model", "cv_f1", "test_accuracy", "test_precision", "test_recall", "test_f1"]
    print(results[shown].round(4).to_string(index=False))

    best = results.loc[0, "model"]
    top = results.loc[0]
    print(f"\nSTEP 5: Best model = {best} (highest cross-validation F1: {top.cv_f1:.4f})")

    print("\nSTEP 6: Saving charts and reports")
    make_charts(charts, results, fitted, best, X_train, X_test, y_train, y_test, y, cv)
    results.to_csv(reports / "model_comparison.csv", index=False)
    pred = fitted[best].predict(X_test)
    write_json(reports / "classification_report.json",
               classification_report(y_test, pred, target_names=LABELS, output_dict=True))
    write_json(reports / "experiment_metadata.json", {
        "dataset": "Wisconsin Diagnostic Breast Cancer (scikit-learn load_breast_cancer)",
        "records": len(X), "features": X.shape[1],
        "train_records": len(X_train), "test_records": len(X_test),
        "positive_class": "malignant", "random_state": SEED,
        "validation": "5-fold StratifiedKFold on training data only",
        "selection_metric": "mean cross-validation F1", "selected_model": best,
        "selected_model_cv_f1": round(float(top.cv_f1), 4),
        "confusion_matrix_[[TN,FP],[FN,TP]]": confusion_matrix(y_test, pred).tolist(),
    })
    table = "\n".join(f"| {r.model} | {r.cv_f1:.4f} | {r.test_accuracy:.4f} | {r.test_f1:.4f} "
                      f"| {r.test_roc_auc:.4f} |" for r in results.itertuples())
    (reports / "model_selection_summary.md").write_text(
        f"# Model Selection Summary\n\nSelected model: **{best}**\n\n"
        "Rule: highest mean F1 in 5-fold cross-validation on the training data. "
        "The test set was not used to choose.\n\n"
        "| Model | CV F1 | Test accuracy | Test F1 | Test ROC-AUC |\n|---|---|---|---|---|\n"
        f"{table}\n\nThis is a student project, not a medical diagnostic tool.\n",
        encoding="utf-8")
    files = sorted(p.relative_to(root).as_posix()
                   for folder in (charts, reports, data_dir) for p in folder.iterdir())
    files.append("OUTPUTS/reports/output_inventory.json")
    write_json(reports / "output_inventory.json", sorted(set(files)))
    print(f"  Charts:  {charts}\n  Reports: {reports}")
    print("\nPROJECT COMPLETED SUCCESSFULLY")
    return results, best
