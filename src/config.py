from pathlib import Path

# project root = one level above src/
ROOT = Path(__file__).resolve().parents[1]

RAW_DATA = ROOT / "data" / "raw" / "students.csv"
CLEAN_DATA = ROOT / "data" / "processed" / "students_clean.csv"
MODEL_PATH = ROOT / "models" / "model.pkl"
METRICS_PATH = ROOT / "reports" / "metrics.json"
FIG_DIR = ROOT / "reports" / "figures"

TARGET = "exam_score"
PASS_MARK = 40
IDEAL_SLEEP = 7.5      # found in EDA, scores peak around 7-8 hrs of sleep
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "study_hours",
    "attendance",
    "sleep_hours",
    "sleep_deviation",
    "screen_time",
    "previous_score",
]

CATEGORICAL_FEATURES = [
    "gender",
    "school_type",
    "parental_education",
    "internet_access",
    "tuition",
    "extracurricular",
]
