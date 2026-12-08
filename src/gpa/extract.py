"""STEP 1 - EXTRACT: raw CSV files -> bronze tables.

Bronze rule: copy the data EXACTLY as it is. No cleaning, no type conversion,
no removing duplicates. We only add metadata columns (where / when it came from).
"""
from datetime import datetime, timezone

import pandas as pd

from .config import load_config
from .warehouse import write_table


def extract_csv(path) -> pd.DataFrame:
    # dtype=str -> keep every value as text. Otherwise pandas would turn "3.30" into 3.3
    #             and "0" into 0, i.e. it would already be changing (transforming) the data.
    # keep_default_na=False -> an empty cell stays "" instead of becoming NaN.
    df = pd.read_csv(path, dtype=str, keep_default_na=False)

    # metadata (lineage): which file, which row, when it was loaded
    df["_source_file"] = path.name
    df["_source_row"] = range(1, len(df) + 1)
    df["_loaded_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return df


def run() -> None:
    cfg = load_config()
    raw_dir, db = cfg["paths"]["raw_dir"], cfg["paths"]["warehouse"]

    for table, filename in cfg["raw_files"].items():
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing raw file: {path}")
        df = extract_csv(path)
        write_table(df, table, db)
        print(f"{filename:28} -> {table:26} {len(df):3} rows")


if __name__ == "__main__":
    run()