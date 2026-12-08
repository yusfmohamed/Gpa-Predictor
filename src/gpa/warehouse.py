"""Small helpers to read and write tables in our SQLite warehouse (one file: gpa.db)."""
import sqlite3
from pathlib import Path

import pandas as pd


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)   # create warehouse/ if missing
    return sqlite3.connect(db_path)


def write_table(df: pd.DataFrame, table: str, db_path: Path) -> None:
    """Full refresh: delete the old table and write the new one.
    Running the pipeline twice gives the same result (idempotent)."""
    with connect(db_path) as con:
        df.to_sql(table, con, if_exists="replace", index=False)


def read_table(table: str, db_path: Path) -> pd.DataFrame:
    with connect(db_path) as con:
        return pd.read_sql(f"SELECT * FROM {table}", con)


def query(sql: str, db_path: Path) -> pd.DataFrame:
    with connect(db_path) as con:
        return pd.read_sql(sql, con)