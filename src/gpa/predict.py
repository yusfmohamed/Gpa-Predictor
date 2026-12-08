"""STEP 6 - PREDICT: your next-semester GPA from the courses you registered.

Loads the model saved by train.py (no retraining), predicts each course,
then combines them into a credit-weighted semester GPA with a likely range.
"""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import ROOT, load_config
from .features import FEATURES
from .warehouse import read_table, write_table


def next_semester(last: str) -> str:
    """'Spring 2025/2026' -> 'Fall 2026/2027';  'Fall 2025/2026' -> 'Spring 2025/2026'."""
    term, years = last.split(" ")
    start, end = map(int, years.split("/"))
    return f"Spring {start}/{end}" if term == "Fall" else f"Fall {end}/{end + 1}"


def to_letter(points: float, scale: dict) -> str:
    """Nearest letter grade (on a tie, prefer the plain letter: 'A' over 'A+')."""
    return min(scale, key=lambda g: (abs(scale[g] - points), len(g)))


def plot(summary: pd.DataFrame, backtest: pd.DataFrame, result: dict, path) -> None:
    BLUE, ORANGE = "#257de0", "#f47230"
    labels = summary["semester"].str.replace(" ", "\n", n=1).tolist()
    new_label = result["semester"].replace(" ", "\n", 1)
    x = list(range(len(labels)))

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(x, summary["gpa"], color=BLUE, lw=2, marker="o", ms=8, label="Actual semester GPA")
    bt = backtest.set_index("semester").reindex(summary["semester"])["predicted_gpa"]
    ax.plot(x, bt.values, color=ORANGE, lw=0, marker="s", ms=8, mfc="white", mew=2,
            label=f"Backtest prediction ({result['model']})")
    lo, hi = result["likely_range"]
    ax.errorbar([len(x)], [result["predicted_gpa"]], yerr=[[result["predicted_gpa"] - lo], [hi - result["predicted_gpa"]]],
                color=ORANGE, marker="s", ms=9, lw=2, capsize=6, label="Next semester prediction (± avg error)")
    ax.annotate(f"{result['predicted_gpa']:.2f}\n({lo:.2f}–{hi:.2f})", (len(x), result["predicted_gpa"]),
                textcoords="offset points", xytext=(14, -10), fontsize=9)
    for xi, y in zip(x, summary["gpa"]):
        ax.annotate(f"{y:.2f}", (xi, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
    ax.set_xticks(x + [len(x)], labels + [new_label])
    ax.set_xlim(-0.4, len(x) + 0.9)
    ax.set_ylim(2.5, 4.0)
    ax.set_title("Semester GPA: history, backtest and next-semester prediction", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def run() -> None:
    cfg = load_config()
    db = cfg["paths"]["warehouse"]
    model = joblib.load(ROOT / "models" / "best_model.joblib")
    info = json.loads((ROOT / "models" / "best_model.json").read_text())

    planned = read_table("gold_planned_features", db)
    summary = read_table("gold_semester_summary", db)

    # 1) predict each course
    planned["predicted_points"] = np.clip(model.predict(planned[FEATURES]), 0, 4)
    planned["likely_grade"] = planned["predicted_points"].apply(lambda p: to_letter(p, cfg["grade_scale"]))

    # 2) combine into semester GPA (credit-weighted) + range from the backtest error
    gpa = float(np.average(planned["predicted_points"], weights=planned["credits"]))
    mae = info["gpa_mae"]

    # 3) what would your cumulative GPA become?
    past_qp = (summary["gpa"] * summary["credits"]).sum()
    past_cr = summary["credits"].sum()
    new_cum = (past_qp + gpa * planned["credits"].sum()) / (past_cr + planned["credits"].sum())

    result = {
        "semester": next_semester(summary["semester"].iloc[-1]),
        "model": info["model"],
        "predicted_gpa": round(gpa, 2),
        "likely_range": [round(max(0, gpa - mae), 2), round(min(4, gpa + mae), 2)],
        "current_cgpa": round(float(summary["cumulative_gpa"].iloc[-1]), 2),
        "projected_cgpa": round(float(new_cum), 2),
    }

    write_table(planned[["code", "title", "credits", "predicted_points", "likely_grade"]],
                "prediction_courses", db)
    reports = cfg["paths"]["reports"]
    reports.mkdir(parents=True, exist_ok=True)
    (reports.parent / "prediction.json").write_text(json.dumps(result, indent=2))
    plot(summary, read_table("model_backtest", db).query("model == @info['model']"),
         result, reports / "prediction.png")

    print(f"Prediction for {result['semester']} (model: {result['model']})\n")
    print(planned[["code", "title", "credits", "predicted_points", "likely_grade"]]
          .round(2).to_string(index=False))
    print(f"\nPredicted semester GPA : {result['predicted_gpa']:.2f}")
    print(f"Likely range           : {result['likely_range'][0]:.2f} - {result['likely_range'][1]:.2f}"
          f"  (± {mae:.2f}, the model's average backtest error)")
    print(f"Cumulative GPA         : {result['current_cgpa']:.2f} -> {result['projected_cgpa']:.2f}")


if __name__ == "__main__":
    run()