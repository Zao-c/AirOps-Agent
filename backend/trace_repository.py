"""SQLite persistence for analysis traces, independent of workflow execution."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from typing import Any, Protocol


class TraceStorageError(RuntimeError):
    """Trace storage cannot complete an operation."""


class TraceRepository(Protocol):
    def save(self, result: dict[str, Any]) -> None: ...
    def get(self, trace_id: str) -> dict[str, Any] | None: ...


class SQLiteTraceRepository:
    def __init__(self, path: Path, max_rows: int):
        self.path = path
        self.max_rows = max_rows
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(path)) as conn, conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS analysis_trace "
                    "(trace_id TEXT PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP, response_json TEXT NOT NULL)"
                )
        except (OSError, sqlite3.Error) as error:
            raise TraceStorageError("无法初始化研判轨迹存储。") from error

    def save(self, result: dict[str, Any]) -> None:
        # A failed insert or retention operation rolls back the entire transaction.
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
        try:
            with closing(sqlite3.connect(self.path)) as conn, conn:
                conn.execute("INSERT INTO analysis_trace(trace_id,response_json) VALUES (?,?)",
                             (result["trace_id"], payload))
                if self.max_rows:
                    conn.execute(
                        "DELETE FROM analysis_trace WHERE rowid NOT IN "
                        "(SELECT rowid FROM analysis_trace ORDER BY created_at DESC, rowid DESC LIMIT ?)",
                        (self.max_rows,),
                    )
        except sqlite3.Error as error:
            raise TraceStorageError("无法保存研判轨迹，请稍后重试。") from error

    def get(self, trace_id: str) -> dict[str, Any] | None:
        try:
            with closing(sqlite3.connect(self.path)) as conn:
                row = conn.execute("SELECT response_json FROM analysis_trace WHERE trace_id=?",
                                   (trace_id,)).fetchone()
            return json.loads(row[0]) if row else None
        except (sqlite3.Error, ValueError) as error:
            raise TraceStorageError("无法读取研判轨迹。") from error
