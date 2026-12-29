# Execution Guide (Windows 11, CMD, Python 3.11)

1. Extract the ZIP.
2. Open the `Task3_ML_Project` folder, click the address bar, type `cmd`, press Enter.
3. Run:

```cmd
python --version
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```

## What you should see
- `python --version`: Python 3.11.x
- after activation: `(venv)` before the prompt
- `main.py`: STEP 1 to STEP 6, a results table, `Best model = Logistic Regression` and `PROJECT COMPLETED SUCCESSFULLY`
- tests: `Ran 6 tests` and `OK`

Last decimals could differ slightly on another computer.

## Shortcut
Double-click `run_project.bat` or `run_tests.bat`.

## Common problems
| Problem | Fix |
|---|---|
| `python` not found | Try `py -3.11 -m venv venv` |
| `No module named src` | Run from the project root folder |
| PermissionError | Close the CSV in Excel |
| Install fails | Check internet, then `python -m pip install --upgrade pip` |
