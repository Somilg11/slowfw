"""Optional Redis-backed rate limit store."""

from __future__ import annotations

import time
import uuid


class RedisRateLimitStore:
    """Sliding-window counter backed by Redis.

    Requires the optional ``redis`` package.  Falls back to a clear error
    at construction time if it is not installed.
    """

    def __init__(
        self, url: str = "redis://localhost:6379/0", *, prefix: str = "slowfw:rl:"
    ) -> None:
        try:
            import redis as _redis  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError(
                "redis is required for RedisRateLimitStore; install with `pip install redis`"
            ) from exc
        self._client = _redis.from_url(url, decode_responses=True)
        self._prefix = prefix

    def hit(self, key: str, limit: int, window: float) -> tuple[int, float]:
        now = time.time()
        cutoff = now - window
        redis_key = f"{self._prefix}{key}"
        pipe = self._client.pipeline()
        pipe.zremrangebyscore(redis_key, "-inf", cutoff)
        member = f"{now}:{uuid.uuid4().hex}"
        pipe.zadd(redis_key, {member: now})
        pipe.zcard(redis_key)
        pipe.expire(redis_key, int(window) + 1)
        results = pipe.execute()
        count = int(results[2])
        # seconds until oldest entry expires
        oldest = self._client.zrange(redis_key, 0, 0, withscores=True)
        if oldest:
            reset_in = window - (now - float(oldest[0][1]))
        else:
            reset_in = window
        return count, max(0.0, reset_in)
