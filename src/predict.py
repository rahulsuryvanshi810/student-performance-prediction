"""
Predict exam score for one student.

Example:
    python -m src.predict --study_hours 3 --attendance 70 --sleep_hours 5.5 --screen_time 5 --previous_score 45
"""
import argparse

import joblib
import pandas as pd

from src.config import MODEL_PATH, PASS_MARK
from src.features import add_features


def predict_score(student: dict, model=None):
    model = model or joblib.load(MODEL_PATH)
    row = add_features(pd.DataFrame([student]))
    return float(model.predict(row)[0])


def main():
    p = argparse.ArgumentParser(description="Predict a student's exam score")
    p.add_argument("--gender", default="Male", choices=["Male", "Female"])
    p.add_argument("--school_type", default="Government", choices=["Government", "Private"])
    p.add_argument("--parental_education", default="High School",
                   choices=["No Formal", "High School", "Graduate", "Post Graduate"])
    p.add_argument("--internet_access", default="Yes", choices=["Yes", "No"])
    p.add_argument("--tuition", default="No", choices=["Yes", "No"])
    p.add_argument("--extracurricular", default="No", choices=["Yes", "No"])
    p.add_argument("--study_hours", type=float, default=4.5)
    p.add_argument("--attendance", type=float, default=80)
    p.add_argument("--sleep_hours", type=float, default=7)
    p.add_argument("--screen_time", type=float, default=3.5)
    p.add_argument("--previous_score", type=float, default=60)
    student = vars(p.parse_args())

    score = predict_score(student)
    print(f"Predicted exam score: {score:.1f}")
    print("Result:", "PASS" if score >= PASS_MARK else "AT RISK (below pass mark)")

    if score < PASS_MARK + 5:
        print("\nTips:")
        if student["study_hours"] < 5:
            print(" - try to increase self study time")
        if student["attendance"] < 85:
            print(" - attend more classes")
        if abs(student["sleep_hours"] - 7.5) > 1:
            print(" - aim for 7-8 hrs of sleep")
        if student["screen_time"] > 3:
            print(" - cut down screen time")


if __name__ == "__main__":
    main()
