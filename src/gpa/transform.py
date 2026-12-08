"""STEP 2 - TRANSFORM: bronze (raw text) -> silver (clean) -> gold (semester summary).

One small function per problem we found while exploring, so each fix
is easy to read, test and debug on its own.
"""
import pandas as pd

from .config import load_config
from .warehouse import read_table, write_table


# ---------------------------------------------------------------- small cleaning functions
def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Problem 2: unclear names -> snake_case."""
    return df.rename(columns={"Semester": "semester", "Course Code": "code",
                              "Course Title": "title", "Cr.": "credits",
                              "Points": "points", "Grade": "grade"})


def fix_title(title: str) -> str:
    """Problem 5: '(Computer Programming (1' -> 'Computer Programming (1)'."""
    title = " ".join(title.split())                      # remove extra spaces
    if title.startswith("(") and title.count("(") > title.count(")"):
        title = title[1:] + ")"
    return title


def add_semester_order(df: pd.DataFrame, term_order: dict) -> pd.DataFrame:
    """Problem 6: 'Fall 2023/2024' -> term='Fall', academic_year='2023/2024',
    semester_idx = 0, 1, 2 ... in real time order."""
    df[["term", "academic_year"]] = df["semester"].str.split(" ", n=1, expand=True)
    first_year = df["academic_year"].str[:4].astype(int)            # "2023/2024" -> 2023
    sort_key = first_year * 10 + df["term"].map(term_order)          # Fall 23/24 -> 20231, Spring -> 20232
    df["semester_idx"] = sort_key.rank(method="dense").astype(int) - 1
    return df


def add_course_info(df: pd.DataFrame) -> pd.DataFrame:
    """Problem 4 + new features: 'SET112' -> dept='SET', level=1."""
    df["code"] = df["code"].str.strip().str.upper()
    df["dept"] = df["code"].str.extract(r"^([A-Z]+)")[0]
    df["level"] = df["code"].str.extract(r"(\d)\d\d$")[0].astype("Int64")   # Int64 allows empty
    return df


def add_grade_points(df: pd.DataFrame, grade_scale: dict) -> pd.DataFrame:
    """Problems 3 + 7: letter -> number, and decide what counts in GPA."""
    df["grade"] = df["grade"].str.strip()
    df["grade_points"] = df["grade"].map(grade_scale)                 # "Pass" -> NaN
    df["counts_in_gpa"] = df["grade_points"].notna() & (df["credits"] > 0)
    return df


# ---------------------------------------------------------------- one function per table
def clean_transcript(bronze: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = rename_columns(bronze.copy())
    df["credits"] = pd.to_numeric(df["credits"])                     # Problem 1: text -> number
    df["points"] = pd.to_numeric(df["points"])
    df["title"] = df["title"].apply(fix_title)
    df = add_semester_order(df, cfg["term_order"])
    df = add_course_info(df)
    df = add_grade_points(df, cfg["grade_scale"])
    cols = ["semester_idx", "semester", "term", "academic_year", "code", "title", "dept",
            "level", "credits", "grade", "grade_points", "points", "counts_in_gpa", "_source_row"]
    return df[cols].sort_values(["semester_idx", "code"]).reset_index(drop=True)


def clean_reported(bronze: pd.DataFrame) -> pd.DataFrame:
    """The GPA the university printed -> numbers (used later to check our math)."""
    df = bronze.rename(columns={"Semester": "semester", "GPA": "reported_gpa",
                                "CGPA": "reported_cgpa", "Pass Hours": "reported_pass_hours"})
    for col in ["reported_gpa", "reported_cgpa", "reported_pass_hours"]:
        df[col] = pd.to_numeric(df[col])
    return df[["semester", "reported_gpa", "reported_cgpa", "reported_pass_hours"]]


def clean_planned(bronze: pd.DataFrame) -> pd.DataFrame:
    """Problem 8: one row per course (registration lists every section)."""
    df = bronze.copy()
    df["credits"] = pd.to_numeric(df["credits"])
    df["title"] = df["title"].apply(fix_title)
    df = add_course_info(df)
    df = df.drop_duplicates(subset="code").reset_index(drop=True)
    return df[["code", "title", "dept", "level", "credits"]]


# ---------------------------------------------------------------- gold
def build_semester_summary(courses: pd.DataFrame, reported: pd.DataFrame) -> pd.DataFrame:
    """One row per semester: our computed GPA next to the university's."""
    g = courses[courses["counts_in_gpa"]].copy()
    g["quality_points"] = g["grade_points"] * g["credits"]
    sem = (g.groupby(["semester_idx", "semester"], as_index=False)
             .agg(n_courses=("code", "count"), credits=("credits", "sum"),
                  quality_points=("quality_points", "sum")))
    sem["gpa"] = sem["quality_points"] / sem["credits"]
    sem["cumulative_credits"] = sem["credits"].cumsum()
    sem["cumulative_gpa"] = sem["quality_points"].cumsum() / sem["cumulative_credits"]
    return sem.merge(reported, on="semester", how="left")   # put university numbers beside ours


# ---------------------------------------------------------------- run
def run() -> None:
    cfg = load_config()
    db = cfg["paths"]["warehouse"]

    courses = clean_transcript(read_table("bronze_transcript", db), cfg)
    reported = clean_reported(read_table("bronze_semester_summary", db))
    planned = clean_planned(read_table("bronze_planned_courses", db))
    summary = build_semester_summary(courses, reported)

    write_table(courses, "silver_courses", db)
    write_table(planned, "silver_planned_courses", db)
    write_table(summary, "gold_semester_summary", db)

    print(f"silver_courses          {len(courses)} rows ({courses['counts_in_gpa'].sum()} count in GPA)")
    print(f"silver_planned_courses  {len(planned)} rows ({planned['credits'].sum():.0f} credit hours)")
    print(f"gold_semester_summary   {len(summary)} rows\n")
    print(summary[["semester_idx", "semester", "credits", "gpa", "reported_gpa",
                   "cumulative_gpa", "reported_cgpa"]].round(2).to_string(index=False))


if __name__ == "__main__":
    run()