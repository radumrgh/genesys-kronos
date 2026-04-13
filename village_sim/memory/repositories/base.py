from __future__ import annotations

import sqlite3
from typing import Any

class BaseRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def _table_columns(self, table_name: str) -> set[str]:
        if not self._table_exists(table_name):
            return set()
        rows = self.connection.execute(f"PRAGMA table_info({table_name})").fetchall()
        return {str(row["name"]) for row in rows}

    def _table_exists(self, table_name: str) -> bool:
        row = self.connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name = ?
            """,
            (table_name,),
        ).fetchone()
        return row is not None
