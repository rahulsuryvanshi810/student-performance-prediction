import json

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import CLEAN_DATA, MODEL_PATH, METRICS_PATH, PASS_MARK, RANDOM_STATE, TARGET
from src.features import add_features, build_preprocessor


def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def make_pipeline(model, preprocessor=None):
    return Pipeline([("prep", preprocessor or build_preprocessor()), ("model", model)])


def load_xy(path=CLEAN_DATA):
    df = add_features(pd.read_csv(path))
    return df.drop(columns=TARGET), df[TARGET]


def split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)


def compare_models(X_train, y_train, models=None):
    models = models or get_models()
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}

    rows = []
    for name, model in models.items():
        scores = cross_validate(make_pipeline(model), X_train, y_train, cv=cv, scoring=scoring)
        rows.append({
            "Model": name,
            "MAE": -scores["test_MAE"].mean(),
            "RMSE": -scores["test_RMSE"].mean(),
            "R2": scores["test_R2"].mean(),
        })
    return pd.DataFrame(rows).set_index("Model").sort_values("RMSE")


def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    actual_fail = y_test < PASS_MARK
    pred_fail = pred < PASS_MARK
    return {
        "MAE": round(mean_absolute_error(y_test, pred), 3),
        "RMSE": round(mean_squared_error(y_test, pred) ** 0.5, 3),
        "R2": round(r2_score(y_test, pred), 3),
        "within_5_marks": round(float((abs(y_test - pred) <= 5).mean()), 3),
        "pass_fail_accuracy": round(float((actual_fail == pred_fail).mean()), 3),
        "fail_recall": round(float((actual_fail & pred_fail).sum() / actual_fail.sum()), 3),
    }


def main():
    X, y = load_xy()
    X_train, X_test, y_train, y_test = split(X, y)

    print("Comparing models (5-fold CV)...")
    results = compare_models(X_train, y_train)
    print(results.round(3), "\n")

    best_name = results.index[0]
    best = make_pipeline(get_models()[best_name]).fit(X_train, y_train)
    metrics = evaluate(best, X_test, y_test)
    print(f"Best model: {best_name}")
    print("Test set:", metrics)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump({"best_model": best_name,
                   "cv_results": results.round(3).to_dict(orient="index"),
                   "test": metrics}, f, indent=2)
    print(f"\nModel saved -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
