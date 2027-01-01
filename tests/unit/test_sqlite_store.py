"""Tests for SQLiteMemoryStore."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import stat
import sys
import threading

import pytest

from slowfw.ai import (
    Agent,
    InMemoryStore,
    MemoryConflictError,
    Message,
    MockLLMProvider,
    SQLiteMemoryStore,
    ToolCall,
)
from slowfw.exceptions import ConfigurationError


def test_trim_preserves_tool_exchange(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "test.db", max_messages=3)
    try:
        msgs = [
            Message(role="user", content="hi"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="t1", name="fn", arguments={})],
            ),
            Message(role="tool", content="result", tool_call_id="t1", name="fn"),
            Message(role="assistant", content="done"),
        ]
        store.save("s1", msgs)
        loaded = store.load("s1")
        assert len(loaded) <= 3
        assert loaded[0].role != "tool"
        roles = [m.role for m in loaded]
        assert roles == ["assistant", "tool", "assistant"]
    finally:
        store.close()


def test_trim_cap_respected_for_oversized_exchange(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "test.db", max_messages=2)
    try:
        msgs = [
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="t1", name="fn", arguments={})],
            )
        ] + [Message(role="tool", content=f"r{i}", tool_call_id="t1", name="fn") for i in range(6)]
        store.save("s1", msgs)
        loaded = store.load("s1")
        assert len(loaded) <= 2
        assert all(m.role != "tool" or loaded[0].role != "tool" for m in loaded)
    finally:
        store.close()


def test_trim_keeps_pending_tool_call(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "test.db", max_messages=1)
    try:
        msgs = [
            Message(role="user", content="q2"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="t1", name="fn", arguments={})],
            ),
        ]
        store.save("s1", msgs)
        loaded = store.load("s1")
        assert len(loaded) == 1
        assert loaded[0].role == "assistant"
        assert loaded[0].tool_calls[0].id == "t1"
    finally:
        store.close()


def test_metadata_preserved(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "test.db")
    try:
        msg = Message(role="user", content="hi", metadata={"key": "value"})
        store.save("s1", [msg])
        loaded = store.load("s1")
        assert loaded[0].metadata == {"key": "value"}
    finally:
        store.close()


def test_empty_optional_strings_preserved(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "test.db")
    try:
        msg = Message(role="tool", content="out", tool_call_id="", name="")
        store.save("s1", [msg])
        loaded = store.load("s1")
        assert loaded[0].tool_call_id == ""
        assert loaded[0].name == ""
    finally:
        store.close()


def test_tool_call_fields_preserved(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "test.db")
    try:
        msg = Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="tc1", name="fn", arguments={"a": 1})],
        )
        store.save("s1", [msg])
        loaded = store.load("s1")
        assert loaded[0].tool_calls[0].id == "tc1"
        assert loaded[0].tool_calls[0].name == "fn"
        assert loaded[0].tool_calls[0].arguments == {"a": 1}
    finally:
        store.close()


def test_empty_save_on_new_session_does_not_evict(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "test.db", max_sessions=1)
    try:
        store.save("s1", [Message(role="user", content="hello")])
        store.save("s2", [])
        loaded = store.load("s1")
        assert len(loaded) == 1
        assert loaded[0].content == "hello"
    finally:
        store.close()


def test_empty_save_replaces_existing_history(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "test.db")
    try:
        store.save("s1", [Message(role="user", content="hello")])
        assert store.generation("s1") == 1
        store.save("s1", [])
        assert store.load("s1") == []
        assert store.generation("s1") == 2
    finally:
        store.close()


def test_zero_session_cap_no_crash(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "test.db", max_sessions=0)
    try:
        store.save("s1", [Message(role="user", content="hi")])
        loaded = store.load("s1")
        assert len(loaded) == 1
    finally:
        store.close()


def test_caps_enforced_on_reopen(tmp_path):
    path = tmp_path / "test.db"
    store1 = SQLiteMemoryStore(path, max_messages=100, max_sessions=100)
    try:
        for i in range(5):
            store1.save(
                f"s{i}",
                [
                    Message(role="user", content="q1"),
                    Message(role="assistant", content="a1"),
                    Message(role="user", content="q2"),
                ],
            )
    finally:
        store1.close()

    store2 = SQLiteMemoryStore(path, max_messages=2, max_sessions=2)
    try:
        remaining = [sid for sid in ("s0", "s1", "s2", "s3", "s4") if store2.load(sid)]
        assert remaining == ["s3", "s4"]
        for sid in remaining:
            assert len(store2.load(sid)) == 2
    finally:
        store2.close()


def test_invalid_limits_raise_configuration_error():
    with pytest.raises(ConfigurationError):
        SQLiteMemoryStore(max_messages=-1)
    with pytest.raises(ConfigurationError):
        SQLiteMemoryStore(max_sessions=-1)
    with pytest.raises(ConfigurationError):
        SQLiteMemoryStore(busy_timeout_ms=-1)


def test_file_permissions_are_private(tmp_path):
    old_umask = os.umask(0o022)
    path = tmp_path / "private.db"
    literal_uri = tmp_path / "file:chat.db"
    try:
        store = SQLiteMemoryStore(path)
        try:
            store.save("s1", [Message(role="user", content="secret")])
        finally:
            store.close()
        if sys.platform != "win32":
            assert stat.S_IMODE(os.stat(path).st_mode) == 0o600

        store2 = SQLiteMemoryStore(literal_uri)
        try:
            store2.save("s1", [Message(role="user", content="secret")])
        finally:
            store2.close()
        if sys.platform != "win32":
            assert stat.S_IMODE(os.stat(literal_uri).st_mode) == 0o600
    finally:
        os.umask(old_umask)


def test_close_is_idempotent(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "test.db")
    store.save("s1", [Message(role="user", content="hi")])
    store.close()
    store.close()


def test_clear(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "test.db")
    try:
        store.save("s1", [Message(role="user", content="hi")])
        store.clear("s1")
        assert store.load("s1") == []
    finally:
        store.close()


def test_stale_generation_raises_conflict(tmp_path):
    path = tmp_path / "test.db"
    store_a = SQLiteMemoryStore(path)
    store_b = SQLiteMemoryStore(path)
    try:
        store_a.save("s1", [Message(role="user", content="turn1")])
        _, gen_b = store_b.load_with_generation("s1")
        assert gen_b == 1

        store_a.save(
            "s1",
            [
                Message(role="user", content="turn1"),
                Message(role="assistant", content="reply1"),
                Message(role="user", content="turn2"),
            ],
        )
        with pytest.raises(MemoryConflictError):
            store_b.save(
                "s1",
                [Message(role="user", content="from b")],
                expected_generation=gen_b,
            )
        # The winning history is intact.
        loaded = store_a.load("s1")
        assert [m.content for m in loaded] == ["turn1", "reply1", "turn2"]
    finally:
        store_a.close()
        store_b.close()


def test_generation_not_reused_after_clear(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "test.db")
    try:
        store.save("s1", [Message(role="user", content="v1")])
        store.clear("s1")
        store.save("s1", [Message(role="user", content="v2")])
        assert store.generation("s1") == 3
        with pytest.raises(MemoryConflictError):
            store.save(
                "s1",
                [Message(role="user", content="stale")],
                expected_generation=1,
            )
        assert store.load("s1")[0].content == "v2"
    finally:
        store.close()


def test_generation_not_reused_after_eviction(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "test.db", max_sessions=1)
    try:
        store.save("s1", [Message(role="user", content="v1")])
        store.save("s2", [Message(role="user", content="other")])
        store.save("s1", [Message(role="user", content="v2")])
        assert store.generation("s1") >= 2
        with pytest.raises(MemoryConflictError):
            store.save(
                "s1",
                [Message(role="user", content="stale")],
                expected_generation=1,
            )
    finally:
        store.close()


def test_concurrent_writes_to_different_sessions(tmp_path):
    path = tmp_path / "test.db"
    stores = [SQLiteMemoryStore(path), SQLiteMemoryStore(path)]
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def writer(idx: int) -> None:
        store = stores[idx]
        session = f"s{idx}"
        try:
            barrier.wait(timeout=5)
            for i in range(10):
                _, gen = store.load_with_generation(session)
                store.save(
                    session,
                    [Message(role="user", content=f"{idx}-{i}")],
                    expected_generation=gen,
                )
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    try:
        threads = [threading.Thread(target=writer, args=(i,)) for i in range(2)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=30)
        assert errors == []
        assert stores[0].load("s0")[0].content == "0-9"
        assert stores[0].load("s1")[0].content == "1-9"
    finally:
        for store in stores:
            store.close()


def test_clear_failure_rolls_back(tmp_path):
    path = tmp_path / "test.db"
    store = SQLiteMemoryStore(path)
    blocker = SQLiteMemoryStore(path)
    try:
        store.save("s1", [Message(role="user", content="keep")])
        store._conn.execute("PRAGMA busy_timeout=10")
        blocker._conn.execute("BEGIN EXCLUSIVE")
        with pytest.raises(sqlite3.OperationalError):
            store.clear("s1")
        blocker._conn.rollback()
        # The connection must not be left inside a transaction.
        store.save("s2", [Message(role="user", content="after")])
        assert store.load("s1")[0].content == "keep"
        assert store.load("s2")[0].content == "after"
    finally:
        store.close()
        blocker.close()


def test_agent_detects_concurrent_turn_conflict(tmp_path):
    path = tmp_path / "test.db"
    memory = SQLiteMemoryStore(path)

    class RacingProvider(MockLLMProvider):
        def complete(self, messages, **kwargs):
            other = SQLiteMemoryStore(path)
            try:
                _, gen = other.load_with_generation("s1")
                other.save(
                    "s1",
                    [
                        Message(role="user", content="hello"),
                        Message(role="assistant", content="from other turn"),
                    ],
                    expected_generation=gen,
                )
            finally:
                other.close()
            return super().complete(messages, **kwargs)

    try:
        memory.save(
            "s1", [Message(role="user", content="earlier"), Message(role="assistant", content="ok")]
        )
        provider = RacingProvider(responses=["reply"])
        agent = Agent(provider=provider, memory=memory)
        with pytest.raises(MemoryConflictError):
            agent.run_sync("hello", session_id="s1")
        # The other writer's history is preserved, not overwritten.
        assert memory.load("s1")[-1].content == "from other turn"
    finally:
        memory.close()


def test_agent_detects_concurrent_turn_conflict_with_supplied_history(tmp_path):
    path = tmp_path / "test.db"
    memory = SQLiteMemoryStore(path)

    class RacingProvider(MockLLMProvider):
        def complete(self, messages, **kwargs):
            other = SQLiteMemoryStore(path)
            try:
                _, gen = other.load_with_generation("s1")
                other.save(
                    "s1",
                    [
                        Message(role="user", content="earlier"),
                        Message(role="assistant", content="from other turn"),
                    ],
                    expected_generation=gen,
                )
            finally:
                other.close()
            return super().complete(messages, **kwargs)

    try:
        memory.save(
            "s1", [Message(role="user", content="earlier"), Message(role="assistant", content="ok")]
        )
        agent = Agent(provider=RacingProvider(responses=["reply"]), memory=memory)
        history = [
            Message(role="user", content="earlier"),
            Message(role="assistant", content="ok"),
        ]
        with pytest.raises(MemoryConflictError):
            agent.run_sync("hello", session_id="s1", history=history)
        # The other writer's history is preserved, not overwritten.
        assert memory.load("s1")[-1].content == "from other turn"
    finally:
        memory.close()


def test_agent_uses_generations_across_turns(tmp_path):
    memory = SQLiteMemoryStore(tmp_path / "test.db")
    try:
        provider = MockLLMProvider(responses=["first reply", "second reply"])
        agent = Agent(provider=provider, memory=memory)
        first = agent.run_sync("first question", session_id="s1")
        assert first.status == "completed"
        assert memory.generation("s1") == 1
        second = agent.run_sync("second question", session_id="s1")
        assert second.status == "completed"
        assert memory.generation("s1") == 2
        contents = [m.content for m in memory.load("s1")]
        assert contents == ["first question", "first reply", "second question", "second reply"]
    finally:
        memory.close()


def test_legacy_store_save_stays_on_event_loop_thread():
    save_threads: list[int] = []

    class RecordingInMemoryStore(InMemoryStore):
        def save(self, session_id, messages, *, expected_generation=None):
            save_threads.append(threading.get_ident())
            return super().save(session_id, messages, expected_generation=expected_generation)

    async def scenario():
        memory = RecordingInMemoryStore()
        agent = Agent(provider=MockLLMProvider(responses=["reply"]), memory=memory)
        result = await agent.run("hello", session_id="s1")
        assert result.status == "completed"
        return threading.get_ident(), memory

    loop_thread, memory = asyncio.run(scenario())
    assert save_threads == [loop_thread]
    assert [m.content for m in memory.load("s1")] == ["hello", "reply"]


def test_sqlite_store_save_offloads_from_event_loop_thread(tmp_path):
    save_threads: list[int] = []

    class RecordingSQLiteStore(SQLiteMemoryStore):
        def save(self, session_id, messages, *, expected_generation=None):
            save_threads.append(threading.get_ident())
            return super().save(session_id, messages, expected_generation=expected_generation)

    async def scenario():
        memory = RecordingSQLiteStore(tmp_path / "test.db")
        try:
            assert memory.offload_safe is True
            agent = Agent(provider=MockLLMProvider(responses=["reply"]), memory=memory)
            result = await agent.run("hello", session_id="s1")
            assert result.status == "completed"
            assert memory.generation("s1") == 1
            return threading.get_ident()
        finally:
            memory.close()

    loop_thread = asyncio.run(scenario())
    assert len(save_threads) == 1
    assert save_threads[0] != loop_thread


def test_sqlite_store_save_does_not_block_event_loop(tmp_path):
    gate = threading.Event()
    started = threading.Event()

    class SlowSaveSQLiteStore(SQLiteMemoryStore):
        def save(self, session_id, messages, *, expected_generation=None):
            started.set()
            # Block until the test releases us, simulating slow SQLite I/O.
            gate.wait(timeout=5)
            return super().save(session_id, messages, expected_generation=expected_generation)

    async def scenario():
        memory = SlowSaveSQLiteStore(tmp_path / "test.db")
        try:
            agent = Agent(provider=MockLLMProvider(responses=["reply"]), memory=memory)
            ticks = 0
            stop = False

            async def ticker():
                nonlocal ticks
                while not stop:
                    ticks += 1
                    await asyncio.sleep(0.01)

            task = asyncio.create_task(ticker())
            run_task = asyncio.create_task(agent.run("hello", session_id="s1"))
            try:
                wait_started = asyncio.get_running_loop().time()
                try:
                    await asyncio.wait_for(asyncio.to_thread(started.wait, 2), timeout=1.0)
                    assert asyncio.get_running_loop().time() - wait_started < 1.0
                    before = ticks
                    await asyncio.sleep(0.1)
                    assert ticks > before
                finally:
                    gate.set()
                result = await run_task
            finally:
                gate.set()
                if not run_task.done():
                    await asyncio.gather(run_task, return_exceptions=True)
                stop = True
                await task
            assert result.status == "completed"
            assert memory.generation("s1") == 1
        finally:
            memory.close()

    asyncio.run(scenario())


def test_sqlite_store_load_with_generation_offloads_from_event_loop_thread(tmp_path):
    load_threads: list[int] = []

    class RecordingSQLiteStore(SQLiteMemoryStore):
        def load_with_generation(self, session_id):
            load_threads.append(threading.get_ident())
            return super().load_with_generation(session_id)

    async def scenario():
        memory = RecordingSQLiteStore(tmp_path / "test.db")
        try:
            # Seed a turn so load has something to read.
            memory.save("s1", [Message(role="user", content="hi")])
            agent = Agent(provider=MockLLMProvider(responses=["reply"]), memory=memory)
            result = await agent.run("hello", session_id="s1")
            assert result.status == "completed"
            return threading.get_ident()
        finally:
            memory.close()

    loop_thread = asyncio.run(scenario())
    assert len(load_threads) == 1
    assert load_threads[0] != loop_thread


def test_sqlite_store_load_offloads_from_event_loop_thread(tmp_path):
    load_threads: list[int] = []

    class LoadOnlySQLiteStore(SQLiteMemoryStore):
        # Hide load_with_generation so the agent falls back to load().
        load_with_generation = None  # type: ignore[assignment]

        def load(self, session_id):
            load_threads.append(threading.get_ident())
            return super().load(session_id)

    async def scenario():
        memory = LoadOnlySQLiteStore(tmp_path / "test.db")
        try:
            memory.save("s1", [Message(role="user", content="hi")])
            agent = Agent(provider=MockLLMProvider(responses=["reply"]), memory=memory)
            result = await agent.run("hello", session_id="s1")
            assert result.status == "completed"
            return threading.get_ident()
        finally:
            memory.close()

    loop_thread = asyncio.run(scenario())
    assert len(load_threads) == 1
    assert load_threads[0] != loop_thread


def test_sqlite_store_clear_offloads_from_event_loop_thread(tmp_path):
    clear_threads: list[int] = []

    class RecordingSQLiteStore(SQLiteMemoryStore):
        def clear(self, session_id):
            clear_threads.append(threading.get_ident())
            return super().clear(session_id)

    async def scenario():
        memory = RecordingSQLiteStore(tmp_path / "test.db")
        try:
            memory.save("s1", [Message(role="user", content="hi")])
            agent = Agent(provider=MockLLMProvider(responses=["reply"]), memory=memory)
            await agent.clear_session("s1")
            return threading.get_ident()
        finally:
            memory.close()

    loop_thread = asyncio.run(scenario())
    assert len(clear_threads) == 1
    assert clear_threads[0] != loop_thread


def test_sqlite_store_clear_waits_for_worker_when_caller_cancelled(tmp_path):
    started = threading.Event()
    release = threading.Event()

    class BlockingSQLiteStore(SQLiteMemoryStore):
        def clear(self, session_id):
            started.set()
            release.wait(timeout=5)
            return super().clear(session_id)

    async def scenario():
        memory = BlockingSQLiteStore(tmp_path / "test.db")
        try:
            memory.save("s1", [Message(role="user", content="hi")])
            agent = Agent(provider=MockLLMProvider(responses=[]), memory=memory)
            task = asyncio.create_task(agent.clear_session("s1"))
            await asyncio.to_thread(started.wait, 2)
            assert started.is_set()
            task.cancel()
            await asyncio.sleep(0.05)
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert memory.load("s1") == []
        finally:
            release.set()
            memory.close()

    asyncio.run(scenario())


def test_top_level_import():
    from slowfw import MemoryConflictError as MCE
    from slowfw import SQLiteMemoryStore as SMS

    assert SMS is SQLiteMemoryStore
    assert MCE is MemoryConflictError
