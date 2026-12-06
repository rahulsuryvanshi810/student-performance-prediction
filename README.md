# Student Exam Score Prediction

Predicting students' final exam scores from their study habits, attendance, sleep, screen time and background, and finding which factors affect marks the most.

Includes a **Streamlit web app** for predictions and a comparison on the **real UCI Student Performance dataset**.

![app](reports/figures/app_screenshot.jpg)

## Dataset
- 1015 rows, 13 columns (`data/raw/students.csv`)
- Synthetic data generated with `src/generate_data.py`, based on common findings about student performance
- Has dirty data on purpose (duplicates, missing values, typos, impossible values) for cleaning practice

| Column | Description |
|---|---|
| gender, school_type | Male/Female, Government/Private |
| parental_education | No Formal / High School / Graduate / Post Graduate |
| internet_access, tuition, extracurricular | Yes/No |
| study_hours | self study hours per day |
| attendance | attendance % |
| sleep_hours | sleep per night |
| screen_time | leisure screen time per day |
| previous_score | previous exam marks |
| **exam_score** | **target** |

## Project Structure
```
student-performance-prediction/
├── data/
│   ├── raw/students.csv
│   ├── processed/students_clean.csv
│   └── uci/                # real UCI dataset
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_real_data_uci.ipynb
├── src/
│   ├── config.py           # paths and settings
│   ├── generate_data.py    # creates the dataset
│   ├── data_cleaning.py    # cleaning functions
│   ├── features.py         # feature engineering + preprocessing pipeline
│   ├── train.py            # model training and evaluation
│   └── predict.py          # predict score for a new student
├── models/model.pkl        # saved model
├── reports/
│   ├── figures/            # all charts
│   ├── html/               # notebooks exported as HTML
│   └── metrics.json
├── app.py                  # Streamlit web app
├── main.py                 # runs the full pipeline
└── requirements.txt
```

## How to Run
```powershell
pip install -r requirements.txt
python main.py
```

Predict for a new student:
```powershell
python -m src.predict --study_hours 3 --attendance 70 --sleep_hours 5.5 --screen_time 5 --previous_score 45
```
```
Predicted exam score: 29.1
Result: AT RISK (below pass mark)

Tips:
 - try to increase self study time
 - attend more classes
 - aim for 7-8 hrs of sleep
 - cut down screen time
```

Run the web app:
```powershell
streamlit run app.py
```

The notebooks in `notebooks/` show the full analysis step by step.

## Results

5-fold cross validation (800 training students):

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| **Ridge Regression** | **4.19** | **5.30** | **0.803** |
| Linear Regression | 4.19 | 5.30 | 0.803 |
| Gradient Boosting | 4.62 | 5.85 | 0.762 |
| Random Forest | 4.85 | 6.22 | 0.731 |
| Decision Tree | 6.10 | 7.93 | 0.563 |

Test set (200 students): **MAE 4.5, RMSE 5.8, R2 0.74**, pass/fail accuracy 90%

![actual vs predicted](reports/figures/07_actual_vs_predicted.png)

## Key Findings
- Study hours and previous score are the strongest predictors
- Sleep has a sweet spot: 7-8 hrs averaged 53 marks vs 39 for 5 hrs or less
- Correlation for sleep was only 0.19 because the relationship is a curve, so I created a `sleep_deviation` feature, which reduced RMSE from 6.0 to 5.3
- Simple linear model performed better than Random Forest / Gradient Boosting
- Gender and school type had almost no effect

![sleep](reports/figures/03_sleep_curve.png)
![importance](reports/figures/09_feature_importance.png)

## Real Data: UCI Student Performance

To check how realistic the synthetic results are, I applied the same approach to the real [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance) dataset (math course, 395 students, grades out of 20). See `notebooks/04_real_data_uci.ipynb`.

- Found 38 students with final grade 0 who still had period grades, probably dropouts / didn't sit the exam, so I removed them for regression
- **With period grades G1, G2:** R2 ≈ 0.92, MAE ≈ 0.7 out of 20
- **Without G1, G2 (early prediction):** R2 only ≈ 0.18, so predicting from background alone is hard
- Top factors: past failures, absences, extra school support (students who get support score lower, likely because weak students are the ones given support)
- Study time matters much less in real data than I assumed in the synthetic data

![uci](reports/figures/uci/04_model_comparison.png)

## Limitations
- Main model is trained on synthetic data, and real data is noisier (see UCI comparison)
- Shows correlation, not causation

## Future Work
- Hyperparameter tuning
- Train the app model on real data with more features (attendance over time, assignment scores)
- Deploy the app on Streamlit Community Cloud

## Data Source
UCI dataset: P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student Performance.* 2008. Licensed under CC BY 4.0.

## Tech Stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Streamlit, Jupyter
