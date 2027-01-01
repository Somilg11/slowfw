"""Optional Redis-backed rate limit store."""

from __future__ import annotations

import logging
import math
import uuid

from ..exceptions import ConfigurationError

logger = logging.getLogger("slowfw.middleware.ratelimit")


class RedisRateLimitStore:
    """Sliding-window counter backed by Redis.

    Requires the optional ``redis`` package.  Falls back to a clear error
    at construction time if it is not installed.
    """

    def __init__(
        self,
        url: str = "redis://localhost:6379/0",
        *,
        prefix: str = "slowfw:rl:",
        timeout: float = 1.0,
    ) -> None:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ConfigurationError("RedisRateLimitStore timeout must be positive and finite.")
        try:
            import redis as _redis  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dep
            raise ConfigurationError(
                "redis is required for RedisRateLimitStore; install with "
                '`pip install "slowfw[redis]"` or `pip install redis`.'
            ) from exc
        self._client = _redis.from_url(
            url,
            decode_responses=True,
            socket_connect_timeout=timeout,
            socket_timeout=timeout,
        )
        self._prefix = prefix

    def _now(self) -> float | None:
        """Shared clock source: use Redis TIME, or ``None`` when it is unavailable."""
        try:
            secs, micros = self._client.time()
            return float(secs) + float(micros) / 1_000_000.0
        except Exception as exc:
            logger.warning("Redis rate limit store clock unavailable; allowing request: %s", exc)
            return None

    async def ahit(self, key: str, limit: int, window: float) -> tuple[int, float]:
        """Async variant that runs Redis I/O in a thread to avoid blocking the event loop."""
        import asyncio

        return await asyncio.to_thread(self.hit, key, limit, window)

    def hit(self, key: str, limit: int, window: float) -> tuple[int, float]:
        now = self._now()
        if now is None:
            # Without the shared clock, do not touch the sorted set: a local
            # timestamp could prune valid history from other workers.
            return 0, window
        cutoff = now - window
        # Include the exact window and limit in the key so policies with
        # different windows or limits do not prune each other's history.
        redis_key = f"{self._prefix}{key}:{float(window)!r}:{limit}"
        member = f"{now}:{uuid.uuid4().hex}"
        try:
            pipe = self._client.pipeline()
            pipe.zremrangebyscore(redis_key, "-inf", cutoff)
            pipe.zadd(redis_key, {member: now})
            # Keep at most limit+1 entries per key: enough to detect over-limit
            # requests without letting a burst exhaust Redis memory.
            pipe.zremrangebyrank(redis_key, 0, -(limit + 2))
            pipe.zcard(redis_key)
            pipe.expire(redis_key, int(window) + 1)
            pipe.zrange(redis_key, 0, 0, withscores=True)
            results = pipe.execute()
            count = int(results[3])
            # Seconds until oldest entry expires, read in the same pipeline as count.
            oldest = results[5]
        except Exception as exc:
            # Fail open with a clear log instead of returning HTTP 500 when
            # Redis is unavailable; operators can monitor this warning.
            logger.warning("Redis rate limit store unavailable; allowing request: %s", exc)
            return 0, window
        if oldest:
            reset_in = window - (now - float(oldest[0][1]))
        else:
            reset_in = window
        return count, max(0.0, reset_in)
