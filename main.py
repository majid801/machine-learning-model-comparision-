"""Entry point: run the whole project."""
from src.pipeline import run_pipeline

if __name__ == "__main__":
    try:
        run_pipeline()
    except PermissionError as error:
        raise SystemExit(f"Close the open output file and run again: {error.filename}")
