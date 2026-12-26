"""SQLite-backed MemoryStore adapter (stdlib only)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import typing as t
from pathlib import Path
from typing import Any

from .agent import Message


class SQLiteMemoryStore:
    """Persistent MemoryStore backed by stdlib sqlite3.

    Preserves Message fields and session separation. Supports retention
    (max_messages) and safe concurrent access via a lock + WAL mode.
    Sessions are evicted by creation time when ``max_sessions`` is exceeded,
    mirroring :class:`InMemoryStore`.
    """

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        max_messages: int = 100,
        max_sessions: int = 10_000,
    ) -> None:
        self._path = str(path)
        self.max_messages = max_messages
        self.max_sessions = max_sessions
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS messages ("
            "session_id TEXT NOT NULL,"
            "idx INTEGER NOT NULL,"
            "data TEXT NOT NULL,"
            "PRIMARY KEY (session_id, idx)"
            ")"
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS sessions ("
            "session_id TEXT PRIMARY KEY,"
            "created_at REAL NOT NULL"
            ")"
        )
        # Migrate any sessions that pre-date the sessions table.
        self._conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id, created_at) "
            "SELECT DISTINCT session_id, ? FROM messages",
            (time.time(),),
        )
        self._conn.commit()

    def _serialize(self, msg: Message) -> str:
        d: dict[str, Any] = {
            "role": msg.role,
            "content": msg.content,
        }
        if getattr(msg, "tool_calls", None):
            d["tool_calls"] = [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in msg.tool_calls
            ]
        if getattr(msg, "tool_call_id", None):
            d["tool_call_id"] = msg.tool_call_id
        if getattr(msg, "name", None):
            d["name"] = msg.name
        return json.dumps(d)

    def _deserialize(self, raw: str) -> Message:
        from .agent import ToolCall

        d = json.loads(raw)
        tc_list = None
        if "tool_calls" in d:
            tc_list = [
                ToolCall(id=t["id"], name=t["name"], arguments=t.get("arguments", {}))
                for t in d["tool_calls"]
            ]
        return Message(
            role=d["role"],
            content=d.get("content", ""),
            tool_calls=tc_list or [],
            tool_call_id=d.get("tool_call_id"),
            name=d.get("name"),
        )

    def load(self, session_id: str) -> list[Message]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT data FROM messages WHERE session_id = ? ORDER BY idx",
                (session_id,),
            ).fetchall()
        return [self._deserialize(r[0]) for r in rows]

    def save(self, session_id: str, messages: t.Sequence[Message]) -> None:
        with self._lock:
            # Determine whether this is a new session.
            exists = (
                self._conn.execute(
                    "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
                is not None
            )

            # Enforce session cap for new sessions, evicting oldest by creation time.
            if not exists and self.max_sessions > 0:
                count = self._conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
                if count >= self.max_sessions:
                    row = self._conn.execute(
                        "SELECT session_id FROM sessions ORDER BY created_at ASC, rowid ASC LIMIT 1"
                    ).fetchone()
                    if row is not None:
                        oldest = row[0]
                        self._conn.execute("DELETE FROM messages WHERE session_id = ?", (oldest,))
                        self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (oldest,))

            if not exists:
                self._conn.execute(
                    "INSERT INTO sessions (session_id, created_at) VALUES (?, ?)",
                    (session_id, time.time()),
                )

            # Clear existing
            self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            # Trim
            trimmed = (
                list(messages)[-self.max_messages :] if self.max_messages > 0 else list(messages)
            )
            for idx, msg in enumerate(trimmed):
                self._conn.execute(
                    "INSERT INTO messages (session_id, idx, data) VALUES (?, ?, ?)",
                    (session_id, idx, self._serialize(msg)),
                )
            self._conn.commit()

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
