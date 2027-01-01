"""SQLite-backed MemoryStore adapter (stdlib only)."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import typing as t
from pathlib import Path
from typing import Any

from ..exceptions import ConfigurationError
from .agent import MemoryConflictError, Message


class SQLiteMemoryStore:
    """Persistent MemoryStore backed by stdlib sqlite3.

    Preserves Message fields and session separation. Supports retention
    (max_messages) and safe concurrent access via a lock, WAL mode and
    ``BEGIN IMMEDIATE`` write transactions. Sessions are evicted by creation
    time when ``max_sessions`` is exceeded, mirroring :class:`InMemoryStore`.

    Optimistic concurrency: ``generation()`` returns a durable revision that
    never repeats, even after ``clear()`` or eviction. Pass it back as
    ``expected_generation`` to ``save()``; a stale value raises
    :class:`MemoryConflictError` instead of overwriting newer history.

    Database files are created and kept with owner-only (``0600``) permissions.
    ``:memory:`` databases do not persist across reopen.
    """

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        max_messages: int = 100,
        max_sessions: int = 10_000,
        busy_timeout_ms: int = 5_000,
    ) -> None:
        self._path = str(path)
        if max_messages < 0:
            raise ConfigurationError("max_messages must be >= 0.")
        if max_sessions < 0:
            raise ConfigurationError("max_sessions must be >= 0.")
        if busy_timeout_ms < 0:
            raise ConfigurationError("busy_timeout_ms must be >= 0.")
        self.max_messages = max_messages
        self.max_sessions = max_sessions
        self.busy_timeout_ms = busy_timeout_ms
        self._lock = threading.Lock()
        self._closed = False
        # Safe to run blocking SQLite operations in a worker thread.
        self.offload_safe = True
        self._create_private_file()
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
        # Switching a freshly created database to WAL can raise
        # ``database is locked`` even with busy_timeout set, so retry it.
        deadline = time.monotonic() + (busy_timeout_ms / 1000.0 if busy_timeout_ms > 0 else 0.0)
        while True:
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
                break
            except sqlite3.OperationalError as exc:
                message = str(exc).lower()
                if "locked" not in message and "busy" not in message:
                    self._conn.close()
                    raise
                if time.monotonic() >= deadline:
                    self._conn.close()
                    raise
                time.sleep(0.01)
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
            "created_at REAL NOT NULL,"
            "generation INTEGER NOT NULL DEFAULT 0"
            ")"
        )
        # Durability table: revisions survive clear() and eviction so a
        # recreated session never reuses an old generation number.
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS revisions ("
            "session_id TEXT PRIMARY KEY,"
            "generation INTEGER NOT NULL"
            ")"
        )
        # Migrate older databases lacking the generation column.
        try:
            self._conn.execute(
                "ALTER TABLE sessions ADD COLUMN generation INTEGER NOT NULL DEFAULT 0"
            )
        except sqlite3.OperationalError:
            pass
        # Migrate any sessions that pre-date the sessions table.
        self._conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id, created_at) "
            "SELECT DISTINCT session_id, ? FROM messages",
            (time.time(),),
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO revisions (session_id, generation) "
            "SELECT session_id, generation FROM sessions"
        )
        self._conn.commit()
        self._restrict_permissions()
        # Enforce configured caps against pre-existing stored histories.
        self._enforce_caps()

    # ------------------------------------------------------------------ helpers

    def _create_private_file(self) -> None:
        """Pre-create a file database with owner-only permissions.

        Pre-creation closes the window where SQLite would create the file
        using the process umask (commonly ``0644``).
        """
        if not self._path or self._path == ":memory:":
            return
        try:
            fd = os.open(self._path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        except FileExistsError:
            # File already exists: adjust permissions without opening another
            # descriptor, which could disturb SQLite's file locks.
            try:
                os.chmod(self._path, 0o600)
            except OSError:
                pass
            return
        except OSError:
            return
        else:
            os.close(fd)
        try:
            os.chmod(self._path, 0o600)
        except OSError:
            pass

    def _restrict_permissions(self) -> None:
        """Keep the database and its sidecar files owner-only."""
        if not self._path or self._path == ":memory:":
            return
        for suffix in ("", "-wal", "-shm", "-journal"):
            p = self._path + suffix
            if os.path.exists(p):
                try:
                    os.chmod(p, 0o600)
                except OSError:
                    pass

    def _serialize(self, msg: Message) -> str:
        d: dict[str, Any] = {
            "role": msg.role,
            "content": msg.content,
        }
        if getattr(msg, "tool_calls", None):
            d["tool_calls"] = [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in msg.tool_calls
            ]
        if getattr(msg, "tool_call_id", None) is not None:
            d["tool_call_id"] = msg.tool_call_id
        if getattr(msg, "name", None) is not None:
            d["name"] = msg.name
        if getattr(msg, "metadata", None):
            d["metadata"] = msg.metadata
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
            metadata=d.get("metadata", {}),
        )

    def _trim_messages(self, messages: list[Message]) -> list[Message]:
        """Trim to at most ``max_messages`` without keeping orphan tool results.

        Tool results whose tool call was trimmed away are dropped. A trailing
        assistant tool-call message is kept even if it is the only retained
        message, because its results have not arrived yet and silently
        discarding the pending call would erase the turn.
        """
        if self.max_messages <= 0:
            return list(messages)
        if len(messages) <= self.max_messages:
            return list(messages)
        trimmed = list(messages[-self.max_messages :])
        while trimmed and trimmed[0].role == "tool":
            trimmed.pop(0)
        return trimmed

    def _read_rows_locked(self, session_id: str) -> list[Message]:
        rows = self._conn.execute(
            "SELECT data FROM messages WHERE session_id = ? ORDER BY idx",
            (session_id,),
        ).fetchall()
        return [self._deserialize(r[0]) for r in rows]

    def _current_generation_locked(self, session_id: str) -> int:
        row = self._conn.execute(
            "SELECT generation FROM revisions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if row is None:
            row = self._conn.execute(
                "SELECT generation FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return int(row[0]) if row is not None else 0

    # ------------------------------------------------------------------ public API

    def load(self, session_id: str) -> list[Message]:
        with self._lock:
            msgs = self._read_rows_locked(session_id)
        # Enforce max_messages on load.
        if self.max_messages > 0 and len(msgs) > self.max_messages:
            msgs = self._trim_messages(msgs)
        return msgs

    def load_with_generation(self, session_id: str) -> tuple[list[Message], int]:
        """Load history together with the generation to pass to ``save()``."""
        with self._lock:
            # Read history and generation from one snapshot so a concurrent
            # writer cannot change the generation between the two reads.
            self._conn.execute("BEGIN")
            try:
                msgs = self._read_rows_locked(session_id)
                generation = self._current_generation_locked(session_id)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        if self.max_messages > 0 and len(msgs) > self.max_messages:
            msgs = self._trim_messages(msgs)
        return msgs, generation

    def generation(self, session_id: str) -> int:
        """Return the durable revision for a session (``0`` if never saved)."""
        with self._lock:
            return self._current_generation_locked(session_id)

    def save(
        self,
        session_id: str,
        messages: t.Sequence[Message],
        *,
        expected_generation: int | None = None,
    ) -> None:
        """Replace a session's history.

        An empty sequence on a new session is a no-op that does not trigger
        eviction. An empty sequence on an existing session replaces its
        history with an empty one. When ``expected_generation`` does not
        match the stored generation, :class:`MemoryConflictError` is raised
        and the stored history is left unchanged.
        """
        msgs = list(messages)
        trimmed = self._trim_messages(msgs)

        with self._lock:
            try:
                # Reserve the write lock before reading so two store instances
                # cannot fail upgrading a stale read snapshot.
                self._conn.execute("BEGIN IMMEDIATE")
                exists = (
                    self._conn.execute(
                        "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
                    ).fetchone()
                    is not None
                )
                current_gen = self._current_generation_locked(session_id)
                if expected_generation is not None and expected_generation != current_gen:
                    self._conn.rollback()
                    raise MemoryConflictError(
                        f"Session {session_id!r} changed concurrently: expected generation "
                        f"{expected_generation}, found {current_gen}."
                    )
                if not msgs and not exists:
                    # A brand-new empty snapshot is a no-op and must not evict.
                    self._conn.rollback()
                    return
                new_gen = current_gen + 1

                # Enforce session cap for new sessions, evicting oldest by creation time.
                if not exists and self.max_sessions > 0:
                    count = self._conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
                    while count >= self.max_sessions and count > 0:
                        row = self._conn.execute(
                            "SELECT session_id FROM sessions ORDER BY created_at ASC, rowid ASC LIMIT 1"
                        ).fetchone()
                        if row is None:
                            break
                        oldest = row[0]
                        self._conn.execute("DELETE FROM messages WHERE session_id = ?", (oldest,))
                        self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (oldest,))
                        count -= 1

                if not exists:
                    self._conn.execute(
                        "INSERT INTO sessions (session_id, created_at, generation) VALUES (?, ?, ?)",
                        (session_id, time.time(), new_gen),
                    )
                else:
                    self._conn.execute(
                        "UPDATE sessions SET generation = ? WHERE session_id = ?",
                        (new_gen, session_id),
                    )
                self._conn.execute(
                    "INSERT INTO revisions (session_id, generation) VALUES (?, ?) "
                    "ON CONFLICT(session_id) DO UPDATE SET generation = excluded.generation",
                    (session_id, new_gen),
                )

                self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
                for idx, msg in enumerate(trimmed):
                    self._conn.execute(
                        "INSERT INTO messages (session_id, idx, data) VALUES (?, ?, ?)",
                        (session_id, idx, self._serialize(msg)),
                    )
                self._conn.commit()
            except MemoryConflictError:
                raise
            except Exception:
                self._conn.rollback()
                raise
            self._restrict_permissions()

    def clear(self, session_id: str) -> None:
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
                self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
                # Advance the durable revision so a stale save after clear
                # conflicts instead of resurrecting the old history.
                current_gen = self._current_generation_locked(session_id)
                self._conn.execute(
                    "INSERT INTO revisions (session_id, generation) VALUES (?, ?) "
                    "ON CONFLICT(session_id) DO UPDATE SET generation = excluded.generation",
                    (session_id, current_gen + 1),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            self._restrict_permissions()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def _enforce_caps(self) -> None:
        """Enforce configured caps against existing stored histories."""
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                # Trim messages in sessions exceeding max_messages.
                if self.max_messages > 0:
                    session_ids = [
                        r[0]
                        for r in self._conn.execute("SELECT session_id FROM sessions").fetchall()
                    ]
                    for sid in session_ids:
                        msgs = self._read_rows_locked(sid)
                        if len(msgs) > self.max_messages:
                            trimmed = self._trim_messages(msgs)
                            if trimmed != msgs:
                                current_gen = self._current_generation_locked(sid)
                                new_gen = current_gen + 1
                                self._conn.execute(
                                    "UPDATE sessions SET generation = ? WHERE session_id = ?",
                                    (new_gen, sid),
                                )
                                self._conn.execute(
                                    "INSERT INTO revisions (session_id, generation) VALUES (?, ?) "
                                    "ON CONFLICT(session_id) DO UPDATE SET generation = excluded.generation",
                                    (sid, new_gen),
                                )
                            self._conn.execute("DELETE FROM messages WHERE session_id = ?", (sid,))
                            for idx, msg in enumerate(trimmed):
                                self._conn.execute(
                                    "INSERT INTO messages (session_id, idx, data) VALUES (?, ?, ?)",
                                    (sid, idx, self._serialize(msg)),
                                )
                # Evict sessions exceeding max_sessions. Revisions are kept.
                if self.max_sessions > 0:
                    count = self._conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
                    while count > self.max_sessions:
                        row = self._conn.execute(
                            "SELECT session_id FROM sessions ORDER BY created_at ASC, rowid ASC LIMIT 1"
                        ).fetchone()
                        if row is None:
                            break
                        oldest = row[0]
                        self._conn.execute("DELETE FROM messages WHERE session_id = ?", (oldest,))
                        self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (oldest,))
                        count -= 1
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            self._restrict_permissions()
