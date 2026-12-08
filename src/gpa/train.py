"""STEP 5 - TRAIN & EVALUATE: baselines vs ML models with a walk-forward backtest.

Walk-forward backtest (the honest test for time-ordered data):
    train on semesters 1-2   -> predict semester 3 -> compare with real grades
    train on semesters 1-3   -> predict semester 4 -> compare
    train on semesters 1-4   -> predict semester 5 -> compare
The model never sees the semester it is tested on - just like real life.
A random train/test split would mix future courses into training (leakage).
"""
import json

import joblib
import numpy as np
import pandas as pd
from .baseline import Baseline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import ROOT, load_config
from .features import FEATURES
from .warehouse import read_table, write_table

FIRST_TEST_SEMESTER = 3       # need at least 2 semesters of training rows before testing

def get_models(random_state: int) -> dict:
    # ordered simple -> complex; on a tie, the simpler one wins
    return {
        "baseline_cumulative_gpa": Baseline("cum_gpa"),
        "baseline_department_gpa": Baseline("dept_gpa"),
        "ridge_regression": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "random_forest": RandomForestRegressor(n_estimators=300, max_depth=3,
                                               min_samples_leaf=3, random_state=random_state),
    }


def semester_gpa(points, credits) -> float:
    return float(np.sum(points * credits) / np.sum(credits))


def backtest(data: pd.DataFrame, models: dict) -> pd.DataFrame:
    rows = []
    for name, model in models.items():
        for k in range(FIRST_TEST_SEMESTER, data["semester_idx"].max() + 1):
            train = data[data["semester_idx"] < k]
            test = data[data["semester_idx"] == k]
            model.fit(train[FEATURES], train["grade_points"])
            pred = np.clip(model.predict(test[FEATURES]), 0, 4)        # grades can't leave 0-4
            actual = semester_gpa(test["grade_points"], test["credits"])
            predicted = semester_gpa(pred, test["credits"])
            rows.append({"model": name, "semester": test["semester"].iloc[0],
                         "actual_gpa": actual, "predicted_gpa": predicted,
                         "gpa_error": abs(predicted - actual),
                         "course_mae": float(np.mean(np.abs(pred - test["grade_points"])))})
    return pd.DataFrame(rows)


def run() -> None:
    cfg = load_config()
    db = cfg["paths"]["warehouse"]
    data = read_table("gold_course_features", db)
    models = get_models(cfg["model"]["random_state"])

    results = backtest(data, models)
    metrics = (results.groupby("model", sort=False)
                      .agg(gpa_mae=("gpa_error", "mean"), gpa_max_error=("gpa_error", "max"),
                           course_mae=("course_mae", "mean"))
                      .reset_index())
    best = metrics.loc[metrics["gpa_mae"].round(3).idxmin()]

    # retrain the winner on ALL rows and save it for predict.py
    final = models[best["model"]].fit(data[FEATURES], data["grade_points"])
    model_dir = ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    joblib.dump(final, model_dir / "best_model.joblib")
    (model_dir / "best_model.json").write_text(json.dumps(
        {"model": best["model"], "gpa_mae": round(float(best["gpa_mae"]), 3),
         "features": FEATURES, "trained_on_rows": len(data)}, indent=2))

    write_table(results, "model_backtest", db)
    write_table(metrics, "model_metrics", db)

    pd.set_option("display.width", 160)
    print("Backtest - predicted vs actual semester GPA:")
    print(results.pivot(index="semester", columns="model", values="predicted_gpa")
                 .join(results.groupby("semester")["actual_gpa"].first())
                 .loc[results["semester"].unique()].round(2).to_string())
    print("\nAverage error per model (lower = better):")
    print(metrics.round(3).to_string(index=False))
    print(f"\nWinner: {best['model']} (off by {best['gpa_mae']:.2f} GPA points on average)")
    print("Saved -> models/best_model.joblib")


if __name__ == "__main__":
    run()