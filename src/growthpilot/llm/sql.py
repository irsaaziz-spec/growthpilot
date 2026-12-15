"""Read-only, sandboxed SQL for the analyst agent (DuckDB, in-memory).

Defence in depth for model-written SQL:

1. **Parser allow-list:** exactly one statement, and it must be a ``SELECT``.
2. **Engine lockdown:** ``enable_external_access = false`` plus
   ``lock_configuration = true``, so file, network, ``COPY``, ``ATTACH`` and extension
   access are impossible even if a crafted query slipped through step 1.
3. **Resource limits:** row cap on results and a wall-clock timeout via ``interrupt``.
"""

from __future__ import annotations

import threading
from typing import Any

import duckdb
import polars as pl


class UnsafeQueryError(ValueError):
    """The query is not a single read-only SELECT."""


class SafeSQL:
    def __init__(
        self,
        tables: dict[str, pl.DataFrame],
        *,
        max_rows: int = 50,
        timeout_s: float = 10.0,
        threads: int = 2,
    ) -> None:
        self.max_rows = max_rows
        self.timeout_s = timeout_s
        self.con = duckdb.connect(":memory:", config={"threads": threads})
        for name, frame in tables.items():
            if not name.isidentifier():
                raise ValueError(f"Invalid table name {name!r}")
            self.con.register(f"_src_{name}", frame.to_arrow())
            self.con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM "_src_{name}"')
            self.con.unregister(f"_src_{name}")
        self.con.execute("SET enable_external_access = false")
        self.con.execute("SET lock_configuration = true")
        self.tables = sorted(tables)

    @staticmethod
    def validate(query: str) -> str:
        statements = duckdb.extract_statements(query)
        if len(statements) != 1:
            raise UnsafeQueryError("Exactly one SQL statement is allowed.")
        if statements[0].type != duckdb.StatementType.SELECT:
            raise UnsafeQueryError(f"Only SELECT is allowed (got {statements[0].type.name}).")
        return query.strip().rstrip(";")

    def query(self, query: str) -> dict[str, Any]:
        sql = self.validate(query)
        timer = threading.Timer(self.timeout_s, self.con.interrupt)
        timer.start()
        try:
            cursor = self.con.execute(f"SELECT * FROM ({sql}) AS q LIMIT {self.max_rows + 1}")
            columns = [d[0] for d in cursor.description or []]
            rows = cursor.fetchall()
        finally:
            timer.cancel()
        truncated = len(rows) > self.max_rows
        rows = rows[: self.max_rows]
        return {
            "columns": columns,
            "rows": [[_jsonable(v) for v in row] for row in rows],
            "row_count": len(rows),
            "truncated": truncated,
        }

    def schema(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for table in self.tables:
            cols = self.con.execute(f'DESCRIBE "{table}"').fetchall()
            out[table] = [f"{c[0]} {c[1]}" for c in cols]
        return out


def _jsonable(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, int | str | bool) or value is None:
        return value
    return str(value)
