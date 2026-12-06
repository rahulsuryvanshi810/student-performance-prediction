"""
Runs the full pipeline:  generate data (if missing) -> clean -> train -> save model

    python main.py
"""
from src import data_cleaning, train
from src.config import RAW_DATA


def run():
    if not RAW_DATA.exists():
        print("Raw data not found, generating it...")
        from src import generate_data
        generate_data.main()

    print("\n=== Step 1: Cleaning data ===")
    data_cleaning.main()

    print("\n=== Step 2: Training models ===")
    train.main()

    print("\nDone. Try a prediction with:")
    print("  python -m src.predict --study_hours 3 --sleep_hours 5.5 --previous_score 45")


if __name__ == "__main__":
    run()
