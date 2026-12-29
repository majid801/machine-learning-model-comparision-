# Module Functionality

```
run_project.bat → main.py → src/pipeline.py → data/ and OUTPUTS/
run_tests.bat   → tests/test_project.py → src/pipeline.py (temporary folder)
```

## main.py
The start button. It calls `run_pipeline()`. If an output file is open in Excel and cannot be overwritten, it prints a clear message. Run with `python main.py`.

## src/pipeline.py
All Machine Learning logic.

| Function | Job | Input → Output |
|---|---|---|
| `load_data` | Load dataset, make malignant = 1 | nothing → X, y |
| `split_data` | Stratified 80/20 split | X, y → four parts |
| `get_models` | Define five pipelines | nothing → dictionary |
| `scores_of` | Get a ranking score for ROC-AUC | model, X → numbers |
| `compare_models` | Cross-validate, train, test, rank | data → results table, fitted models |
| `save_chart` | Save and close a chart | folder, name → PNG |
| `make_charts` | Draw the five charts | results → PNG files |
| `write_json` | Save a JSON file | path, data → file |
| `run_pipeline` | Runs all steps in order | folder → results, best model name |

## src/__init__.py and tests/__init__.py
Empty files that mark these folders as Python packages.

## tests/test_project.py
Six tests:
1. Dataset is 569 x 30.
2. Target is separate from features and 212 records are malignant.
3. Split is 455/114, stratified, with no shared record.
4. All five algorithms exist.
5. The selected model has the highest CV F1.
6. All outputs are created and not empty.

Tests 5 and 6 run the whole project in a temporary folder, so your real outputs are not changed.

## requirements.txt
The five libraries with fixed versions that work on Python 3.11, so everyone gets the same setup.

## run_project.bat and run_tests.bat
Double-click on Windows. Each moves to the project folder, creates `venv` if missing, installs requirements, then runs the project or the tests. The first run needs internet for installation.
