"""STEP 4 - FEATURES: turn course history into numbers a model can learn from.

THE RULE (no data leakage): features for a course taken in semester k are
computed ONLY from semesters < k. That is exactly the information you will
have when you predict the real next semester.

One row = one course. Target (what we predict) = grade_points of that course.
"""
import numpy as np
import pandas as pd

from .config import load_config
from .warehouse import read_table, write_table

FEATURES = ["cum_gpa", "last_sem_gpa", "trend", "dept_gpa", "dept_n",
            "level_gpa", "level", "credits", "sem_credits"]

SMOOTHING = 3   # how many "virtual courses" at your overall GPA to blend into small groups


def weighted_gpa(d: pd.DataFrame) -> float:
    """Credit-weighted GPA of a group of courses."""
    return float(np.average(d["grade_points"], weights=d["credits"]))


def smoothed_gpa(group: pd.DataFrame, overall: float) -> float:
    """GPA of a small group, pulled towards your overall GPA.

    1 course with an A+ does not prove you get 4.0 in that whole category.
    smoothed = (n * group_gpa + SMOOTHING * overall) / (n + SMOOTHING)
      n = 0  -> overall GPA (no information yet)
      n = 1  -> mostly overall GPA
      n = 18 -> mostly the group's own GPA (lots of evidence)
    """
    n = len(group)
    if n == 0:
        return overall
    return (n * weighted_gpa(group) + SMOOTHING * overall) / (n + SMOOTHING)


def make_features(history: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """history = graded courses BEFORE the semester; targets = courses OF the semester."""
    overall = weighted_gpa(history)
    per_sem = history.groupby("semester_idx").apply(weighted_gpa, include_groups=False)

    out = targets.copy()
    out["cum_gpa"] = overall                                  # everything so far
    out["last_sem_gpa"] = per_sem.iloc[-1]                    # most recent semester
    out["trend"] = (np.polyfit(per_sem.index, per_sem.values, 1)[0]   # GPA change per semester
                    if len(per_sem) >= 2 else 0.0)
    out["dept_gpa"] = [smoothed_gpa(history[history["dept"] == d], overall) for d in out["dept"]]
    out["dept_n"] = [int((history["dept"] == d).sum()) for d in out["dept"]]
    out["level_gpa"] = [smoothed_gpa(history[history["level"] == lv], overall) for lv in out["level"]]
    out["sem_credits"] = targets["credits"].sum()             # workload of that semester
    return out


def build_training_set(courses: pd.DataFrame) -> pd.DataFrame:
    """One row per graded course from semester 1 on (semester 0 has no history)."""
    graded = courses[courses["counts_in_gpa"] == 1]
    rows = []
    for k in sorted(graded["semester_idx"].unique())[1:]:
        history = graded[graded["semester_idx"] < k]          # <-- the no-leakage line
        rows.append(make_features(history, graded[graded["semester_idx"] == k]))
    return pd.concat(rows, ignore_index=True)


def run() -> None:
    db = load_config()["paths"]["warehouse"]
    courses = read_table("silver_courses", db)
    planned = read_table("silver_planned_courses", db)

    train = build_training_set(courses)
    graded = courses[courses["counts_in_gpa"] == 1]
    future = make_features(graded, planned)                   # ALL history -> next semester

    keep = ["semester_idx", "semester", "code", "title", "dept"] + FEATURES + ["grade_points"]
    write_table(train[keep], "gold_course_features", db)
    write_table(future[["code", "title", "dept"] + FEATURES], "gold_planned_features", db)

    pd.set_option("display.width", 160)
    print(f"gold_course_features   {len(train)} rows (semesters {train.semester_idx.min()}-{train.semester_idx.max()})")
    print(f"gold_planned_features  {len(future)} rows (your next semester)\n")
    print(future[["code", "title"] + FEATURES].round(2).to_string(index=False))


if __name__ == "__main__":
    run()