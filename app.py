"""
Streamlit app - predict a student's exam score

    streamlit run app.py
"""
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import FIG_DIR, METRICS_PATH, MODEL_PATH, PASS_MARK, IDEAL_SLEEP
from src.predict import predict_score

st.set_page_config(page_title="Student Score Predictor", page_icon="📚", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("📚 Student Exam Score Predictor")
st.caption("Enter a student's details in the sidebar to predict their final exam score.")

# ---------------- sidebar inputs ----------------
st.sidebar.header("Student details")

st.sidebar.subheader("Habits")
study_hours = st.sidebar.slider("Self study (hrs/day)", 0.0, 10.0, 4.5, 0.5)
attendance = st.sidebar.slider("Attendance (%)", 40, 100, 80)
sleep_hours = st.sidebar.slider("Sleep (hrs/night)", 4.0, 10.0, 7.0, 0.5)
screen_time = st.sidebar.slider("Screen time (hrs/day)", 0.0, 10.0, 3.5, 0.5)
previous_score = st.sidebar.slider("Previous exam score", 0, 100, 60)

st.sidebar.subheader("Background")
gender = st.sidebar.radio("Gender", ["Male", "Female"], horizontal=True)
school_type = st.sidebar.radio("School type", ["Government", "Private"], horizontal=True)
parental_education = st.sidebar.selectbox(
    "Parent's education", ["No Formal", "High School", "Graduate", "Post Graduate"], index=1)
internet_access = st.sidebar.radio("Internet access", ["Yes", "No"], horizontal=True)
tuition = st.sidebar.radio("Tuition", ["Yes", "No"], index=1, horizontal=True)
extracurricular = st.sidebar.radio("Extracurricular", ["Yes", "No"], index=1, horizontal=True)

student = dict(
    gender=gender, school_type=school_type, parental_education=parental_education,
    internet_access=internet_access, tuition=tuition, extracurricular=extracurricular,
    study_hours=study_hours, attendance=attendance, sleep_hours=sleep_hours,
    screen_time=screen_time, previous_score=previous_score,
)

tab1, tab2, tab3 = st.tabs(["Prediction", "Insights", "Model performance"])

# ---------------- prediction ----------------
with tab1:
    score = max(0.0, min(100.0, predict_score(student, model)))

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted score", f"{score:.1f} / 100")
    c2.metric("Result", "PASS ✅" if score >= PASS_MARK else "AT RISK ⚠️")
    c3.metric("Margin from pass mark", f"{score - PASS_MARK:+.1f}")

    if score < PASS_MARK:
        st.error(f"This student is predicted below the pass mark ({PASS_MARK}).")
    elif score < PASS_MARK + 5:
        st.warning("Close to the pass mark. Small improvements can help.")
    else:
        st.success("On track to pass.")

    st.subheader("What if habits change?")
    scenarios = {
        "Current": {},
        "+2 hrs study": {"study_hours": min(study_hours + 2, 10)},
        "95% attendance": {"attendance": max(attendance, 95)},
        "-2 hrs screen": {"screen_time": max(screen_time - 2, 0)},
        f"{IDEAL_SLEEP} hrs sleep": {"sleep_hours": IDEAL_SLEEP},
    }
    scenarios["All of these"] = {k: v for s in list(scenarios.values()) for k, v in s.items()}
    what_if = pd.Series({k: predict_score({**student, **v}, model) for k, v in scenarios.items()}).clip(0, 100)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    colors = ["#B0BEC5"] + ["#2E86AB"] * 4 + ["#4C9F70"]
    ax.barh(what_if.index, what_if.values, color=colors)
    ax.axvline(PASS_MARK, color="#D1495B", ls="--", label="Pass mark")
    for i, v in enumerate(what_if.values):
        ax.text(v + 0.5, i, f"{v:.1f}", va="center")
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Predicted score")
    ax.legend(loc="lower right")
    st.pyplot(fig)

    tips = []
    if study_hours < 5:
        tips.append("Increase self-study time, the biggest factor in the model.")
    if attendance < 85:
        tips.append("Attend more classes.")
    if abs(sleep_hours - IDEAL_SLEEP) > 1:
        tips.append("Aim for 7-8 hours of sleep. Too little and too much both lower scores.")
    if screen_time > 3:
        tips.append("Reduce leisure screen time.")
    if tips:
        st.subheader("Tips")
        for t in tips:
            st.markdown(f"- {t}")

# ---------------- insights ----------------
with tab2:
    st.markdown("Charts from the analysis (see `notebooks/02_eda.ipynb`).")
    c1, c2 = st.columns(2)
    c1.image(str(FIG_DIR / "03_sleep_curve.png"), caption="Scores peak at 7-8 hrs of sleep")
    c2.image(str(FIG_DIR / "09_feature_importance.png"), caption="What the model relies on most")
    st.image(str(FIG_DIR / "02_numeric_vs_score.png"), caption="Numeric features vs exam score")
    st.image(str(FIG_DIR / "04_categorical_vs_score.png"), caption="Categorical features vs exam score")

# ---------------- model performance ----------------
with tab3:
    metrics = json.loads(METRICS_PATH.read_text())
    t = metrics["test"]
    st.markdown(f"**Best model:** {metrics['best_model']}  (tested on 200 unseen students)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE", f"{t['MAE']:.2f} marks")
    c2.metric("RMSE", f"{t['RMSE']:.2f}")
    c3.metric("R²", f"{t['R2']:.3f}")
    c4.metric("Pass/fail accuracy", f"{t['pass_fail_accuracy']:.0%}")

    st.subheader("Cross-validation results")
    st.dataframe(pd.DataFrame(metrics["cv_results"]).T.round(3), width="stretch")
    st.image(str(FIG_DIR / "07_actual_vs_predicted.png"))

st.caption("Note: the model is trained on synthetic data and shows associations, not proven causes.")
