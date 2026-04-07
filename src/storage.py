from __future__ import annotations

from pathlib import Path
from typing import Iterable

import duckdb
import pandas as pd

from src.config import DB_PATH, SQL_DIR, ensure_project_dirs


def get_connection(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    ensure_project_dirs()
    return duckdb.connect(str(DB_PATH), read_only=read_only)


def execute_sql_files(paths: Iterable[Path]) -> None:
    with get_connection() as conn:
        for path in paths:
            conn.execute(path.read_text(encoding="utf-8"))


def refresh_schema() -> None:
    execute_sql_files([SQL_DIR / "schema.sql", SQL_DIR / "aggregations.sql"])


def write_dataframe_table(df: pd.DataFrame, table_name: str) -> None:
    with get_connection() as conn:
        conn.register("frame_input", df)
        conn.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM frame_input")
        conn.unregister("frame_input")
    refresh_schema()


def read_sql(query: str) -> pd.DataFrame:
    with get_connection(read_only=True) as conn:
        return conn.execute(query).df()


def table_exists(table_name: str) -> bool:
    query = """
        SELECT COUNT(*) AS table_count
        FROM information_schema.tables
        WHERE table_name = ?
    """
    with get_connection(read_only=True) as conn:
        result = conn.execute(query, [table_name]).fetchone()
    return bool(result and result[0])
