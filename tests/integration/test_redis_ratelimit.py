from __future__ import annotations

import os
import sys
import types
import uuid

import pytest

from slowfw import SlowAPI
from slowfw.exceptions import ConfigurationError
from slowfw.middleware import RateLimitMiddleware, RedisRateLimitStore


class _FakePipe:
    def __init__(self, client: _FakeRedis) -> None:
        self._client = client
        self._ops: list[tuple[str, tuple]] = []

    def zremrangebyscore(self, key: str, min_score: float | str, max_score: float | str) -> None:
        self._ops.append(("zremrangebyscore", (key, min_score, max_score)))

    def zadd(self, key: str, mapping: dict) -> None:
        self._ops.append(("zadd", (key, mapping)))

    def zremrangebyrank(self, key: str, start: int, end: int) -> None:
        self._ops.append(("zremrangebyrank", (key, start, end)))

    def zcard(self, key: str) -> None:
        self._ops.append(("zcard", (key,)))

    def expire(self, key: str, seconds: int) -> None:
        self._ops.append(("expire", (key, seconds)))

    def zrange(self, key: str, start: int, end: int, withscores: bool = False) -> None:
        self._ops.append(("zrange", (key, start, end, withscores)))

    def execute(self) -> list:
        return [getattr(self._client, f"_{op}")(*args) for op, args in self._ops]


class _FakeRedis:
    def __init__(self) -> None:
        self._data: dict[str, list[tuple[str, float]]] = {}
        self._expires: dict[str, float] = {}
        self.now = 1000.0

    def time(self) -> tuple[int, int]:
        return int(self.now), round((self.now % 1) * 1_000_000)

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def _purge_expired(self, key: str | None = None) -> None:
        keys = [key] if key is not None else list(self._expires)
        for item in keys:
            deadline = self._expires.get(item)
            if deadline is not None and deadline <= self.now:
                self._data.pop(item, None)
                self._expires.pop(item, None)

    def _entries(self, key: str) -> list[tuple[str, float]]:
        self._purge_expired(key)
        return self._data.get(key, [])

    def _store_entries(self, key: str, entries: list[tuple[str, float]]) -> None:
        if entries:
            self._data[key] = entries
        else:
            self._data.pop(key, None)
            self._expires.pop(key, None)

    def _zremrangebyscore(self, key: str, min_score: float | str, max_score: float | str) -> int:
        entries = self._entries(key)
        kept = []
        for member, score in entries:
            below_min = min_score != "-inf" and score < float(min_score)
            above_max = max_score != "+inf" and score > float(max_score)
            if below_min or above_max:
                kept.append((member, score))
        removed = len(entries) - len(kept)
        self._store_entries(key, kept)
        return removed

    def _zadd(self, key: str, mapping: dict) -> int:
        entries = self._entries(key)
        added = 0
        for member, score in mapping.items():
            for index, (existing, _) in enumerate(entries):
                if existing == member:
                    entries[index] = (member, float(score))
                    break
            else:
                entries.append((member, float(score)))
                added += 1
        self._store_entries(key, entries)
        return added

    def _zremrangebyrank(self, key: str, start: int, end: int) -> int:
        ordered = sorted(self._entries(key), key=lambda item: (item[1], item[0]))
        count = len(ordered)
        if count == 0:
            return 0
        first = start if start >= 0 else count + start
        last = end if end >= 0 else count + end
        first = max(0, first)
        last = min(count - 1, last)
        if first > last or first >= count or last < 0:
            return 0
        removed = last - first + 1
        del ordered[first : last + 1]
        self._store_entries(key, ordered)
        return removed

    def _zcard(self, key: str) -> int:
        return len(self._entries(key))

    def _expire(self, key: str, seconds: int) -> bool:
        if not self._entries(key):
            return False
        self._expires[key] = self.now + seconds
        return True

    def _zrange(self, key: str, start: int, end: int, withscores: bool = False) -> list:
        ordered = sorted(self._entries(key), key=lambda item: (item[1], item[0]))
        count = len(ordered)
        if count == 0:
            return []
        first = start if start >= 0 else count + start
        last = end if end >= 0 else count + end
        first = max(0, first)
        last = min(count - 1, last)
        if first > last or first >= count or last < 0:
            return []
        selected = ordered[first : last + 1]
        return selected if withscores else [member for member, _ in selected]

    def pipeline(self) -> _FakePipe:
        return _FakePipe(self)

    def zrange(self, key: str, start: int, end: int, withscores: bool = False) -> list:
        return self._zrange(key, start, end, withscores=withscores)


@pytest.fixture
def fake_redis(monkeypatch):
    client = _FakeRedis()
    module = types.ModuleType("redis")
    module.from_url = lambda *args, **kwargs: client
    monkeypatch.setitem(sys.modules, "redis", module)
    return client


def test_redis_rate_limit_store_on_both_protocols(fake_redis, make_client) -> None:
    app = SlowAPI()
    store = RedisRateLimitStore()
    app.use(RateLimitMiddleware(limit=2, window=60, store=store))

    @app.get("/ping")
    def ping() -> dict:
        return {"ok": True}

    client = make_client(app)
    first = client.get("/ping")
    second = client.get("/ping")
    third = client.get("/ping")
    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429
    assert third.headers.get("retry-after") is not None


@pytest.mark.parametrize("timeout", [float("inf"), float("nan"), 0.0, -1.0])
def test_redis_rate_limit_store_rejects_invalid_timeout(fake_redis, timeout) -> None:
    with pytest.raises(ConfigurationError):
        RedisRateLimitStore(timeout=timeout)


def test_redis_rate_limit_store_fails_open_when_clock_unavailable(fake_redis) -> None:
    store = RedisRateLimitStore()
    fake_redis.time = lambda: (_ for _ in ()).throw(RuntimeError("no time"))
    assert store.hit("client", 1, 60.0) == (0, 60.0)
    assert fake_redis._data == {}


def test_redis_rate_limit_store_isolates_windows_and_limits(fake_redis) -> None:
    store = RedisRateLimitStore()
    store.hit("client", 1, 60.0)
    store.hit("client", 1, 60.00001)
    store.hit("client", 2, 60.0)
    assert len(fake_redis._data) == 3


def test_redis_rate_limit_store_allows_request_after_window_expires(fake_redis) -> None:
    store = RedisRateLimitStore()
    assert store.hit("client", 2, 10.0)[0] == 1
    assert store.hit("client", 2, 10.0)[0] == 2
    assert store.hit("client", 2, 10.0)[0] == 3

    fake_redis.advance(10.1)

    count, reset_in = store.hit("client", 2, 10.0)
    assert count == 1
    assert reset_in == pytest.approx(10.0)


def test_redis_rate_limit_store_expires_redis_key(fake_redis) -> None:
    store = RedisRateLimitStore()
    store.hit("client", 2, 10.0)
    assert len(fake_redis._data) == 1
    redis_key = next(iter(fake_redis._data))
    assert fake_redis._expires[redis_key] == pytest.approx(fake_redis.now + 11)

    fake_redis.advance(12.0)
    fake_redis._purge_expired()
    assert fake_redis._data == {}


def test_redis_rate_limit_store_bounds_sorted_set_size(fake_redis) -> None:
    store = RedisRateLimitStore()
    for _ in range(25):
        store.hit("client", 3, 60.0)

    assert len(fake_redis._data) == 1
    entries = next(iter(fake_redis._data.values()))
    assert len(entries) == 4


def test_redis_rate_limit_store_shares_key_between_instances(fake_redis) -> None:
    first = RedisRateLimitStore()
    second = RedisRateLimitStore()

    assert first.hit("client", 2, 60.0)[0] == 1
    assert second.hit("client", 2, 60.0)[0] == 2
    assert first.hit("client", 2, 60.0)[0] == 3


def test_redis_rate_limit_store_with_real_redis() -> None:
    redis = pytest.importorskip("redis")
    url = os.environ.get("SLOWFW_TEST_REDIS_URL", "redis://localhost:6379/15")
    probe = redis.from_url(url, socket_connect_timeout=0.5, socket_timeout=0.5)
    try:
        probe.ping()
    except Exception as exc:
        pytest.skip(f"Redis unavailable: {exc}")

    prefix = f"slowfw:rl:test:{uuid.uuid4().hex}:"
    try:
        first = RedisRateLimitStore(url, prefix=prefix)
        second = RedisRateLimitStore(url, prefix=prefix)
        assert first.hit("client", 2, 60.0)[0] == 1
        assert second.hit("client", 2, 60.0)[0] == 2
        assert first.hit("client", 2, 60.0)[0] == 3
    finally:
        for key in probe.scan_iter(match=f"{prefix}*"):
            probe.delete(key)
        probe.close()
