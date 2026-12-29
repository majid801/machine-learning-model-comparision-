# Task 3: Machine Learning Model Comparison

## About the Project

For this project, I worked with the Wisconsin Breast Cancer Dataset to understand how different Machine Learning algorithms perform on a classification problem.

I implemented five algorithms, trained them using the dataset, and compared their results to find out which model performed best.

The main purpose was to get practical experience with Machine Learning, model training, evaluation and comparison.

## Dataset Information

I used the Wisconsin Breast Cancer Dataset available in Scikit-learn.

| Property | Details |
|---|---|
| Dataset | Wisconsin Breast Cancer |
| Total Records | 569 |
| Total Features | 30 |
| Malignant Cases | 212 |
| Benign Cases | 357 |
| Missing Values | 0 |
| Problem Type | Binary Classification |

## Algorithms Used

I selected five commonly used Machine Learning algorithms for this project.

1. **Logistic Regression:** Used to predict whether a record belongs to one of two classes.
2. **Decision Tree:** Makes predictions by following a series of simple decision rules.
3. **Random Forest:** Uses multiple decision trees and combines their predictions.
4. **Support Vector Machine (SVM):** Finds a suitable boundary to separate the two classes.
5. **Gradient Boosting:** Builds models one after another, with each model working to improve the previous results.

## How the Project Works

I followed these steps while developing the project:

1. Loaded the Wisconsin Breast Cancer dataset.
2. Checked the dataset size, features and class distribution.
3. Separated the input features and target variable.
4. Divided the data into 80% training data and 20% testing data.
5. Applied stratified 5-fold cross-validation.
6. Trained all five Machine Learning algorithms.
7. Compared their performance using different evaluation metrics.
8. Selected the best model based on the highest average cross-validation F1-score.
9. Evaluated the models using the test dataset.
10. Generated charts and saved the results in report files.

**How did I select the best model?**

I used the average F1-score from 5-fold cross-validation to select the best model. The test data was kept separate for final performance evaluation.

## Project Results

After running the project, I got the following results:

### Model Performance Comparison

| Algorithm | CV F1-Score | Test Accuracy |
|---|---:|---:|
| Logistic Regression | 0.9640 | 96.49% |
| Support Vector Machine | 0.9610 | 97.37% |
| Gradient Boosting | 0.9553 | 96.49% |
| Random Forest | 0.9434 | 96.49% |
| Decision Tree | 0.8971 | 87.72% |

### Best Performing Model

**Logistic Regression**

Based on the cross-validation results, Logistic Regression achieved the highest average F1-score and was selected as the best model.

Its final test results were:

- Cross-validation F1-score: 0.9640
- Test accuracy: 96.49%
- Test precision: 0.9750
- Test recall: 0.9286
- Test F1-score: 0.9512

One interesting observation was that SVM achieved slightly higher test accuracy than Logistic Regression. However, I selected Logistic Regression because it performed best under the cross-validation-based selection method used in this project.

## Project Visualizations

To make the results easier to understand, I generated different charts during execution.

### 1. Model Comparison

This chart compares the performance of all five algorithms.

### 2. Confusion Matrix

This chart helps understand the correct and incorrect predictions made by the selected model.

### 3. ROC Curve

This chart shows how well the models distinguish between the two classes at different classification thresholds.

### 4. Learning Curve

This chart helps understand how model performance changes as the amount of training data increases.

### 5. Dataset Class Distribution

This chart shows the distribution of malignant and benign records in the dataset.

All generated charts are available in:

`outputs/charts/`

## Generated Reports

After running the project, the results are automatically saved in the `outputs/reports/` folder.

The folder contains:

- Model comparison results.
- Classification report.
- Experiment details.
- Model selection summary.
- Output inventory.

These reports help review the results without running the complete project again.

## Project Documentation

I have also included separate documentation files to explain the project in more detail.

| Document | What it covers |
|---|---|
| [01 - Project Overview](DOCUMENTATION/01_PROJECT_OVERVIEW.md) | Basic introduction to the project |
| [02 - Algorithms Explained](DOCUMENTATION/02_ALGORITHMS_EXPLAINED.md) | How the five algorithms work |
| [03 - Step-by-Step Workflow](DOCUMENTATION/03_STEP_BY_STEP_WORKFLOW.md) | Project execution process |
| [04 - Module Functionality](DOCUMENTATION/04_MODULE_FUNCTIONALITY.md) | Purpose of each Python module |
| [05 - Evaluation Metrics](DOCUMENTATION/05_EVALUATION_METRICS.md) | Different performance metrics |
| [06 - Outputs Explained](DOCUMENTATION/06_OUTPUTS_EXPLAINED.md) | Understanding the generated results |
| [07 - Evaluator Questions and Answers](DOCUMENTATION/07_EVALUATOR_QUESTIONS_AND_ANSWERS.md) | Questions and answers about the project |
| [08 - Execution Guide](DOCUMENTATION/08_EXECUTION_GUIDE.md) | How to install and run the project |

## Project Execution Video

I have included an animated walkthrough to explain the project and its execution process.

**[▶ Watch Project Execution Walkthrough](VIDEO/project_execution_walkthrough.mp4)**

The narration script is also available here:

[Read the Video Narration Script](VIDEO/narration_script.md)

## How to Run the Project

Follow these steps to run the project on a Windows computer.

### Requirements

- Python 3.11 or later
- pip
- Windows

### Step 1: Clone the Repository

```cmd
git clone https://github.com/majid801/machine-learning-model-comparision-.git
```

### Step 2: Open the Project Folder

```cmd
cd machine-learning-model-comparision-
```

### Step 3: Create a Virtual Environment

```cmd
python -m venv venv
```

### Step 4: Activate the Environment

```cmd
venv\Scripts\activate
```

### Step 5: Install Required Libraries

```cmd
pip install -r requirements.txt
```

### Step 6: Run the Project

```cmd
python main.py
```

### Step 7: Run the Tests

```cmd
python -m unittest discover -s tests -v
```

## Project Folder Structure

The project is organized into separate folders to keep the code, documentation and generated results easy to find.

```text
Task3_ML_Project/
│
├── data/
│
├── src/
│   └── pipeline.py
│
├── tests/
│   └── test_project.py
│
├── DOCUMENTATION/
│   ├── 01_PROJECT_OVERVIEW.md
│   ├── 02_ALGORITHMS_EXPLAINED.md
│   ├── 03_STEP_BY_STEP_WORKFLOW.md
│   ├── 04_MODULE_FUNCTIONALITY.md
│   ├── 05_EVALUATION_METRICS.md
│   ├── 06_OUTPUTS_EXPLAINED.md
│   ├── 07_EVALUATOR_QUESTIONS_AND_ANSWERS.md
│   └── 08_EXECUTION_GUIDE.md
│
├── outputs/
│   ├── charts/
│   ├── images/
│   ├── reports/
│   └── screenshots/
│
├── VIDEO/
│   ├── project_execution_walkthrough.mp4
│   └── narration_script.md
│
├── main.py
├── requirements.txt
├── README.md
├── run_project.bat
├── run_tests.bat
└── .gitignore
```

## Testing

I also performed unit testing to check whether the main parts of the project were working correctly.

The project includes six tests covering:

- Dataset dimensions.
- Separation of input features and target.
- Availability of all five algorithms.
- Stratified training and testing split.
- Generation of output files.
- Correct selection of the best model.

**Final Test Result: All 6 tests passed successfully.**

## What I Learned

While working on this project, I got practical experience with:

- Working with real-world datasets.
- Understanding and implementing Machine Learning algorithms.
- Training and comparing classification models.
- Using cross-validation.
- Evaluating model performance.
- Creating visualizations.
- Organizing Python projects.
- Writing and running unit tests.

## Disclaimer

This project was developed for learning and academic purposes. The predictions are experimental and should not be used for actual medical diagnosis or treatment decisions.
