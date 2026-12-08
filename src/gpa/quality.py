"""STEP 2b - DATA QUALITY: automatic checks on silver + gold tables.

Every check answers one yes/no question about the data.
  critical = True  -> if it fails, the pipeline STOPS (wrong data must never reach the model)
  critical = False -> warning only: print it, but continue
"""
import sys
from datetime import datetime, timezone

import pandas as pd

from .config import load_config
from .warehouse import read_table, write_table

results = []   # each check adds one row here


def check(name: str, passed: bool, detail: str = "", critical: bool = True) -> None:
    results.append({"check": name, "critical": critical, "passed": bool(passed),
                    "detail": "ok" if passed else detail})


def run() -> None:
    cfg = load_config()
    db = cfg["paths"]["warehouse"]
    bronze = read_table("bronze_transcript", db)
    courses = read_table("silver_courses", db)
    planned = read_table("silver_planned_courses", db)
    summary = read_table("gold_semester_summary", db)
    gpa_rows = courses[courses["counts_in_gpa"] == 1]

    # ---------- completeness: did we lose or invent rows?
    check("no_rows_lost_bronze_to_silver", len(courses) == len(bronze),
          f"bronze {len(bronze)} rows vs silver {len(courses)} rows")
    check("no_missing_values", courses[["code", "credits", "grade"]].notna().all().all(),
          "some rows have empty code / credits / grade")

    # ---------- validity: are values allowed?
    known = set(cfg["grade_scale"]) | set(cfg["non_gpa_grades"])
    unknown = sorted(set(courses["grade"]) - known)
    check("grades_are_known", not unknown, f"unknown grades {unknown} -> add them to config.yaml")
    check("credits_not_negative", (courses["credits"] >= 0).all(), "negative credits found")
    check("gpa_between_0_and_4", summary["gpa"].between(0, 4).all(), "a semester GPA is outside 0-4")

    # ---------- uniqueness: no duplicates
    dup = courses.duplicated(subset=["semester", "code"]).sum()
    check("no_duplicate_course_in_semester", dup == 0, f"{dup} duplicate rows")
    dup_p = planned.duplicated(subset="code").sum()
    check("no_duplicate_planned_course", dup_p == 0, f"{dup_p} duplicate planned courses")

    # ---------- consistency: does our data agree with itself and with the university?
    diff = (gpa_rows["credits"] * gpa_rows["grade_points"] - gpa_rows["points"]).abs()
    check("points_equal_credits_x_grade_points", (diff < 0.05).all(),
          f"{(diff >= 0.05).sum()} rows disagree -> grade_scale in config.yaml is wrong")
    d_gpa = (summary["gpa"].round(2) - summary["reported_gpa"]).abs().max()
    check("semester_gpa_matches_university", d_gpa <= 0.01, f"max difference {d_gpa:.3f}")
    d_cgpa = (summary["cumulative_gpa"].round(2) - summary["reported_cgpa"]).abs().max()
    check("cumulative_gpa_matches_university", d_cgpa <= 0.01, f"max difference {d_cgpa:.3f}")
    d_hours = (summary["cumulative_credits"] - summary["reported_pass_hours"]).abs().max()
    check("credit_hours_match_university", d_hours == 0, f"max difference {d_hours} hours")

    # ---------- warnings: worth knowing, not worth stopping for
    odd = courses.loc[~courses["code"].str.fullmatch(r"[A-Z]{3}\d{3}"), "code"].tolist()
    check("course_codes_follow_pattern", not odd, f"unusual codes: {odd}", critical=False)
    retake = sorted(set(planned["code"]) & set(gpa_rows["code"]))
    check("planned_courses_not_already_taken", not retake, f"already taken: {retake}", critical=False)

    # ---------- report
    report = pd.DataFrame(results)
    report["run_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_table(report, "dq_results", db)

    for r in results:
        icon = "PASS" if r["passed"] else ("FAIL" if r["critical"] else "WARN")
        print(f"[{icon}] {r['check']:38} {r['detail']}")

    failed = [r["check"] for r in results if r["critical"] and not r["passed"]]
    if failed:
        print(f"\n{len(failed)} critical check(s) failed -> pipeline stopped.")
        sys.exit(1)        # exit code 1 = "error", so the next step will not run
    print(f"\nAll critical checks passed ({len(results)} checks).")


if __name__ == "__main__":
    run()