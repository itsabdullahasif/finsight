"""SQLite persistence layer for FinSight."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd


DEFAULT_DB_PATH = os.path.join("data", "finsight.db")


SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    description TEXT NOT NULL,
    amount REAL NOT NULL,
    category TEXT,
    account TEXT,
    source_file TEXT,
    ingested_at TEXT NOT NULL,
    type TEXT
);

CREATE INDEX IF NOT EXISTS idx_transactions_date ON transactions(date);
CREATE INDEX IF NOT EXISTS idx_transactions_category ON transactions(category);

CREATE TABLE IF NOT EXISTS budgets (
    category TEXT PRIMARY KEY,
    monthly_limit REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS category_overrides (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    description_pattern TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL
);
"""


@contextmanager
def _connect(db_path: str = DEFAULT_DB_PATH):
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.executescript(SCHEMA)


def insert_transactions(
    df: pd.DataFrame,
    source_file: str = "",
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    """Insert rows from ``df`` into the transactions table. Returns row count."""
    if df is None or df.empty:
        return 0
    init_db(db_path)
    work = df.copy()
    if "category" not in work.columns:
        work["category"] = None
    if "type" not in work.columns:
        work["type"] = work["amount"].apply(lambda v: "income" if v > 0 else "expense")
    work["account"] = work.get("account", "default")
    work["date"] = pd.to_datetime(work["date"]).dt.strftime("%Y-%m-%d")
    ingested_at = datetime.utcnow().isoformat(timespec="seconds")

    rows = [
        (
            r["date"], r["description"], float(r["amount"]),
            r.get("category"), r.get("account", "default"),
            source_file, ingested_at, r.get("type"),
        )
        for r in work.to_dict(orient="records")
    ]
    with _connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO transactions
              (date, description, amount, category, account, source_file, ingested_at, type)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def load_transactions(db_path: str = DEFAULT_DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with _connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT id, date, description, amount, category, account, "
            "source_file, ingested_at, type FROM transactions ORDER BY date",
            conn,
        )
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    return df


def update_category(transaction_id: int, category: str, db_path: str = DEFAULT_DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE transactions SET category = ? WHERE id = ?",
            (category, transaction_id),
        )


def set_budget(category: str, monthly_limit: float, db_path: str = DEFAULT_DB_PATH) -> None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO budgets(category, monthly_limit)
            VALUES (?, ?)
            ON CONFLICT(category) DO UPDATE SET monthly_limit = excluded.monthly_limit
            """,
            (category, float(monthly_limit)),
        )


def delete_budget(category: str, db_path: str = DEFAULT_DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM budgets WHERE category = ?", (category,))


def load_budgets(db_path: str = DEFAULT_DB_PATH) -> Dict[str, float]:
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("SELECT category, monthly_limit FROM budgets")
        return {row[0]: float(row[1]) for row in cur.fetchall()}


def add_override(
    description_pattern: str, category: str, db_path: str = DEFAULT_DB_PATH
) -> None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO category_overrides(description_pattern, category)
            VALUES (?, ?)
            ON CONFLICT(description_pattern) DO UPDATE SET category = excluded.category
            """,
            (description_pattern, category),
        )


def load_overrides(db_path: str = DEFAULT_DB_PATH) -> List[Tuple[str, str]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            "SELECT description_pattern, category FROM category_overrides"
        )
        return [(r[0], r[1]) for r in cur.fetchall()]


def clear_all(db_path: str = DEFAULT_DB_PATH) -> None:
    """Wipe every table (used by the 'reset' button in the UI and by tests)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM transactions")
        conn.execute("DELETE FROM budgets")
        conn.execute("DELETE FROM category_overrides")


def transaction_count(db_path: str = DEFAULT_DB_PATH) -> int:
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("SELECT COUNT(*) FROM transactions")
        return int(cur.fetchone()[0])
