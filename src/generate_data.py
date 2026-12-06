"""
Creates the student dataset (data/raw/students.csv).

The data is synthetic. Relationships are based on common findings
(more study / attendance = better marks, 7-8 hrs sleep is best, etc.)
with random noise. Some dirty data is added on purpose for cleaning practice.

    python -m src.generate_data
"""
import numpy as np
import pandas as pd

from src.config import RAW_DATA


def make_dataset(n=1000, seed=7):
    rng = np.random.default_rng(seed)

    gender = rng.choice(["Male", "Female"], n)
    school_type = rng.choice(["Government", "Private"], n, p=[0.55, 0.45])
    parental_education = rng.choice(["No Formal", "High School", "Graduate", "Post Graduate"],
                                    n, p=[0.12, 0.40, 0.33, 0.15])
    internet_access = rng.choice(["Yes", "No"], n, p=[0.78, 0.22])
    tuition = rng.choice(["Yes", "No"], n, p=[0.45, 0.55])
    extracurricular = rng.choice(["Yes", "No"], n, p=[0.40, 0.60])

    study_hours = np.clip(rng.normal(4.5, 2.0, n), 0, 10).round(1)
    attendance = np.clip(rng.normal(80, 10, n), 45, 100).round(0)
    sleep_hours = np.clip(rng.normal(7.0, 1.2, n), 4, 10).round(1)
    previous_score = np.clip(45 + 3.5 * study_hours + rng.normal(0, 12, n), 20, 100).round(0)
    screen_time = np.clip(rng.normal(3.5, 1.5, n), 0, 10).round(1)

    edu_effect = pd.Series(parental_education).map(
        {"No Formal": 0, "High School": 1.5, "Graduate": 3.0, "Post Graduate": 4.0}).to_numpy()

    score = (
        -2
        + 3.2 * study_hours
        + 0.22 * attendance
        + 0.35 * previous_score
        - 1.6 * (sleep_hours - 7.5) ** 2
        - 1.0 * screen_time
        + edu_effect
        + 2.0 * (internet_access == "Yes")
        + 2.5 * (tuition == "Yes")
        + 1.0 * (extracurricular == "Yes")
        + 0.5 * (school_type == "Private")
        + rng.normal(0, 5, n)
    )

    df = pd.DataFrame({
        "student_id": [f"S{i:04d}" for i in range(1, n + 1)],
        "gender": gender,
        "school_type": school_type,
        "parental_education": parental_education,
        "internet_access": internet_access,
        "tuition": tuition,
        "extracurricular": extracurricular,
        "study_hours": study_hours,
        "attendance": attendance,
        "sleep_hours": sleep_hours,
        "screen_time": screen_time,
        "previous_score": previous_score,
        "exam_score": np.clip(score, 0, 100).round(0),
    })

    # ---- add dirty data ----
    for col, frac in [("study_hours", 0.04), ("sleep_hours", 0.03),
                      ("parental_education", 0.05), ("internet_access", 0.02)]:
        idx = rng.choice(n, int(n * frac), replace=False)
        df.loc[idx, col] = np.nan

    typo_idx = rng.choice(n, 40, replace=False)
    df.loc[typo_idx[:15], "gender"] = df.loc[typo_idx[:15], "gender"].str.lower()
    df.loc[typo_idx[15:25], "gender"] = df.loc[typo_idx[15:25], "gender"] + " "
    df.loc[typo_idx[25:], "gender"] = df.loc[typo_idx[25:], "gender"].str[0]

    df.loc[rng.choice(n, 5, replace=False), "attendance"] = [105, 120, 110, 130, 115]
    df.loc[rng.choice(n, 4, replace=False), "study_hours"] = [-2, -1, 18, 25]

    df = pd.concat([df, df.sample(15, random_state=1)]).sample(frac=1, random_state=2)
    return df.reset_index(drop=True)


def main():
    df = make_dataset()
    RAW_DATA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DATA, index=False)
    print(f"Saved {df.shape} -> {RAW_DATA}")


if __name__ == "__main__":
    main()
