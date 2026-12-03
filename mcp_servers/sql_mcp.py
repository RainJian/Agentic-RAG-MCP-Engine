"""FastMCP Server 3: Read-only NL2SQL analytics server backed by DuckDB."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import duckdb
from fastmcp import FastMCP

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings

mcp = FastMCP("sql-analytics-mcp")

_FORBIDDEN_RE = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|CREATE|REPLACE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL|LOAD|INSTALL|VACUUM)\b",
    re.IGNORECASE,
)
_ALLOWED_START_RE = re.compile(r"^\s*(SELECT|WITH|SHOW|DESCRIBE|EXPLAIN)\b", re.IGNORECASE)


def _db_path() -> Path:
    settings = load_settings()
    return Path(settings["project"]["root_dir"]) / "data" / "analytics.duckdb"


def _validate_readonly_sql(sql: str) -> str:
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("Empty SQL query.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are blocked for safety.")
    if "--" in cleaned or "/*" in cleaned:
        raise ValueError("SQL comments are blocked by security policy.")
    if not _ALLOWED_START_RE.match(cleaned):
        raise ValueError("Only read-only SELECT/WITH/SHOW/DESCRIBE/EXPLAIN queries are allowed.")
    m = _FORBIDDEN_RE.search(cleaned)
    if m:
        raise ValueError(f"Blocked forbidden SQL keyword: {m.group(1).upper()}")
    return cleaned


@mcp.tool()
def get_schema() -> dict[str, Any]:
    """Inspect all tables, columns, types, and row counts in the read-only analytics DuckDB."""
    db_file = _db_path()
    if not db_file.exists():
        raise FileNotFoundError(f"Missing DuckDB database: {db_file}")

    con = duckdb.connect(str(db_file), read_only=True)
    try:
        tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        schema: dict[str, Any] = {}
        for tbl in tables:
            cols = con.execute(f"DESCRIBE {tbl}").fetchall()
            cnt = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            sample_cur = con.execute(f"SELECT * FROM {tbl} LIMIT 3")
            sample_cols = [d[0] for d in (sample_cur.description or [])]
            sample_rows = [
                {col: val for col, val in zip(sample_cols, r)}
                for r in sample_cur.fetchall()
            ]
            distinct_vals: dict[str, list[Any]] = {}
            for c in cols:
                col_name, col_type = c[0], str(c[1]).upper()
                if "VARCHAR" in col_type or "INT" in col_type:
                    d_rows = con.execute(
                        f"SELECT DISTINCT {col_name} FROM {tbl} LIMIT 12"
                    ).fetchall()
                    if 0 < len(d_rows) <= 8:
                        distinct_vals[col_name] = [x[0] for x in d_rows]
            schema[tbl] = {
                "row_count": int(cnt),
                "columns": [{"name": c[0], "type": c[1]} for c in cols],
                "distinct_values": distinct_vals,
                "sample_rows": sample_rows,
            }
        return {"database": str(db_file), "tables": schema}
    finally:
        con.close()


@mcp.tool()
def execute_sql(sql: str, max_rows: int = 100) -> dict[str, Any]:
    """Execute a validated read-only SQL query against the DuckDB analytics database.

    Args:
        sql: Read-only SELECT/WITH query. Mutating/DDL statements are strictly blocked.
        max_rows: Maximum rows to return (1-200).
    """
    max_rows = max(1, min(int(max_rows), 200))
    safe_sql = _validate_readonly_sql(sql)

    db_file = _db_path()
    if not db_file.exists():
        raise FileNotFoundError(f"Missing DuckDB database: {db_file}")

    con = duckdb.connect(str(db_file), read_only=True)
    try:
        cur = con.execute(safe_sql)
        columns = [desc[0] for desc in (cur.description or [])]
        rows = cur.fetchmany(max_rows)
        serialized_rows = [
            {col: val for col, val in zip(columns, row)} for row in rows
        ]
        return {
            "sql": safe_sql,
            "columns": columns,
            "row_count": len(serialized_rows),
            "rows": serialized_rows,
        }
    finally:
        con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sql-analytics-mcp FastMCP server.")
    parser.add_argument(
        "--transport",
        default="streamable-http",
        choices=["stdio", "streamable-http", "sse"],
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8103)
    args = parser.parse_args()

    if args.transport != "stdio":
        mcp.run(transport=args.transport, host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
