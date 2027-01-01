"""Regression tests for RetryLLMProvider and retryable provider failures."""

from __future__ import annotations

import asyncio
import email.utils
import http.client
import io
import json
import logging
import threading
import time
import typing as t
import urllib.error
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from slowfw.ai import (
    LLMChunk,
    LLMProviderError,
    LLMResponse,
    Message,
    MockLLMProvider,
    OpenAICompatibleProvider,
    RetryableLLMProviderError,
    RetryLLMProvider,
)
from slowfw.exceptions import ConfigurationError

USER = [Message(role="user", content="hi")]


class _PartialStreamProvider:
    """Yields one chunk, then fails with a retryable error."""

    def __init__(self) -> None:
        self.calls = 0

    def stream(self, messages: t.Any, **kwargs: t.Any) -> t.Iterator[LLMChunk]:
        self.calls += 1
        yield LLMChunk(delta="Hello")
        raise RetryableLLMProviderError("stream broke: secret-payload")


class _FailOnceStreamProvider:
    def __init__(self, fail_until: int = 1) -> None:
        self.calls = 0
        self._fail_until = fail_until

    def stream(self, messages: t.Any, **kwargs: t.Any) -> t.Iterator[LLMChunk]:
        self.calls += 1
        if self.calls <= self._fail_until:
            raise RetryableLLMProviderError("transient failure")
        yield LLMChunk(delta="ok")
        yield LLMChunk(finish_reason="stop")


class _DualProvider:
    """Exposes both complete() and stream() so duplicate calls are visible."""

    def __init__(self) -> None:
        self.complete_calls = 0
        self.stream_calls = 0

    def complete(self, messages: t.Any, **kwargs: t.Any) -> LLMResponse:
        self.complete_calls += 1
        return LLMResponse(content="complete")

    def stream(self, messages: t.Any, **kwargs: t.Any) -> t.Iterator[LLMChunk]:
        self.stream_calls += 1
        yield LLMChunk(delta="stream")
        yield LLMChunk(finish_reason="stop")


class _CompleteOnlyProvider:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages: t.Any, **kwargs: t.Any) -> LLMResponse:
        self.calls += 1
        return LLMResponse(content="one two")


class _FakeResp:
    def __init__(self, body: bytes | Exception) -> None:
        self._body = body

    def read(self) -> bytes:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body

    def __enter__(self) -> _FakeResp:
        return self

    def __exit__(self, *args: t.Any) -> None:
        pass

    def __iter__(self) -> t.Iterator[bytes]:
        if isinstance(self._body, Exception):
            raise self._body
        return iter(io.BytesIO(self._body))


class _InterruptedLineResp(_FakeResp):
    """Emits SSE lines, then fails with IncompleteRead mid-body."""

    def __init__(self, lines: list[bytes], error: Exception) -> None:
        super().__init__(b"")
        self._lines = lines
        self._error = error

    def __iter__(self) -> t.Iterator[bytes]:
        def gen() -> t.Iterator[bytes]:
            yield from self._lines
            raise self._error

        return gen()


def _json_response(content: str = "ok") -> bytes:
    return json.dumps(
        {
            "model": "test-model",
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }
    ).encode()


class TestStreamingFallback:
    def test_sync_stream_raises_after_partial_output(self) -> None:
        primary = _PartialStreamProvider()
        fallback = MockLLMProvider(responses=["fallback"])
        provider = RetryLLMProvider(
            primary,
            fallbacks=[fallback],
            max_attempts=3,
            base_delay=0.0,
            max_delay=0.0,
            jitter=False,
        )
        chunks: list[str] = []
        with pytest.raises(RetryableLLMProviderError):
            for chunk in provider.stream(USER):
                chunks.append(chunk.delta)
        assert chunks == ["Hello"]
        assert primary.calls == 1
        assert fallback.calls == []

    def test_async_stream_raises_after_partial_output(self) -> None:
        primary = _PartialStreamProvider()
        fallback = MockLLMProvider(responses=["fallback"])
        provider = RetryLLMProvider(
            primary,
            fallbacks=[fallback],
            max_attempts=3,
            base_delay=0.0,
            max_delay=0.0,
            jitter=False,
        )

        async def collect() -> list[str]:
            chunks: list[str] = []
            with pytest.raises(RetryableLLMProviderError):
                async for chunk in provider.astream(USER):
                    chunks.append(chunk.delta)
            return chunks

        assert asyncio.run(collect()) == ["Hello"]
        assert primary.calls == 1
        assert fallback.calls == []

    def test_stream_retries_before_first_chunk(self) -> None:
        primary = _FailOnceStreamProvider(fail_until=1)
        fallback = MockLLMProvider(responses=["fallback"])
        provider = RetryLLMProvider(
            primary,
            fallbacks=[fallback],
            max_attempts=3,
            base_delay=0.0,
            max_delay=0.0,
            jitter=False,
        )
        chunks = list(provider.stream(USER))
        assert "".join(chunk.delta for chunk in chunks) == "ok"
        assert primary.calls == 2
        assert fallback.calls == []

    def test_stream_falls_back_before_first_chunk(self) -> None:
        primary = _FailOnceStreamProvider(fail_until=10)
        fallback = MockLLMProvider(responses=["fallback"])
        provider = RetryLLMProvider(
            primary,
            fallbacks=[fallback],
            max_attempts=2,
            base_delay=0.0,
            max_delay=0.0,
            jitter=False,
        )
        chunks = list(provider.stream(USER))
        assert "".join(chunk.delta for chunk in chunks) == "fallback"
        assert primary.calls == 2
        assert len(fallback.calls) == 1

    def test_stream_uses_provider_stream_once_without_duplicate_calls(self) -> None:
        dual = _DualProvider()
        provider = RetryLLMProvider(dual, max_attempts=3, base_delay=0.0, max_delay=0.0)

        chunks = list(provider.stream(USER))
        assert "".join(chunk.delta for chunk in chunks) == "stream"
        assert dual.stream_calls == 1
        assert dual.complete_calls == 0

        async def drain() -> list[LLMChunk]:
            return [chunk async for chunk in provider.astream(USER)]

        achunks = asyncio.run(drain())
        assert "".join(chunk.delta for chunk in achunks) == "stream"
        assert dual.stream_calls == 2
        assert dual.complete_calls == 0

    def test_stream_without_stream_method_uses_complete_once(self) -> None:
        primary = _CompleteOnlyProvider()
        provider = RetryLLMProvider(primary, max_attempts=3, base_delay=0.0, max_delay=0.0)
        chunks = list(provider.stream(USER))
        assert "".join(chunk.delta for chunk in chunks) == "one two"
        assert chunks[-1].finish_reason == "stop"
        assert primary.calls == 1


class TestCancellation:
    def test_acomplete_cancellation_stops_retries_and_fallbacks(self) -> None:
        started = threading.Event()

        class _Failing:
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, messages: t.Any, **kwargs: t.Any) -> LLMResponse:
                self.calls += 1
                started.set()
                raise RetryableLLMProviderError("busy")

        primary = _Failing()
        fallback = MockLLMProvider(responses=["fallback"])
        provider = RetryLLMProvider(
            primary,
            fallbacks=[fallback],
            max_attempts=5,
            base_delay=0.1,
            max_delay=0.1,
            jitter=False,
        )

        async def run() -> None:
            task = asyncio.create_task(provider.acomplete(USER))
            while not started.is_set():
                await asyncio.sleep(0.005)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(run())
        # Without cancellation propagation the worker would retry every 0.1s.
        time.sleep(0.35)
        assert primary.calls == 1
        assert fallback.calls == []

    def test_astream_cancellation_stops_retries_and_fallbacks(self) -> None:
        started = threading.Event()

        class _FailingStream:
            def __init__(self) -> None:
                self.calls = 0

            def stream(self, messages: t.Any, **kwargs: t.Any) -> t.Iterator[LLMChunk]:
                self.calls += 1
                started.set()
                raise RetryableLLMProviderError("busy")
                yield LLMChunk()  # pragma: no cover - makes this a generator

        primary = _FailingStream()
        fallback = MockLLMProvider(responses=["fallback"])
        provider = RetryLLMProvider(
            primary,
            fallbacks=[fallback],
            max_attempts=5,
            base_delay=0.1,
            max_delay=0.1,
            jitter=False,
        )

        async def run() -> None:
            stream = provider.astream(USER)
            task = asyncio.create_task(stream.__anext__())
            while not started.is_set():
                await asyncio.sleep(0.005)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await stream.aclose()

        asyncio.run(run())
        time.sleep(0.35)
        assert primary.calls == 1
        assert fallback.calls == []


class TestRetryableProviderFailures:
    def test_incomplete_read_is_retryable_and_retried(self) -> None:
        provider = OpenAICompatibleProvider(
            model="test-model",
            api_key="sk-test",
            base_url="http://localhost:11434/v1",
        )
        incomplete = _FakeResp(http.client.IncompleteRead(b"partial-secret"))
        with patch("urllib.request.urlopen", return_value=incomplete):
            with pytest.raises(RetryableLLMProviderError) as excinfo:
                provider.complete(USER)
        assert "partial-secret" not in str(excinfo.value)

        wrapped = RetryLLMProvider(provider, max_attempts=2, base_delay=0.0, max_delay=0.0)
        with patch(
            "urllib.request.urlopen",
            side_effect=[
                _FakeResp(http.client.IncompleteRead(b"partial-secret")),
                _FakeResp(_json_response("recovered")),
            ],
        ) as mocked:
            response = wrapped.complete(USER)
        assert response.content == "recovered"
        assert mocked.call_count == 2

    def test_interrupted_stream_body_raises_retryable_error(self) -> None:
        provider = OpenAICompatibleProvider(
            model="test-model",
            api_key="sk-test",
            base_url="http://localhost:11434/v1",
        )
        resp = _InterruptedLineResp(
            [b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n', b"\n"],
            http.client.IncompleteRead(b"partial-secret"),
        )
        chunks: list[str] = []
        with patch("urllib.request.urlopen", return_value=resp):
            with pytest.raises(RetryableLLMProviderError):
                for chunk in provider.stream(USER):
                    chunks.append(chunk.delta)
        assert chunks == ["Hi"]

    def test_truncated_stream_before_output_is_retried(self) -> None:
        provider = OpenAICompatibleProvider(
            model="test-model",
            api_key="sk-test",
            base_url="http://localhost:11434/v1",
        )
        wrapped = RetryLLMProvider(provider, max_attempts=2, base_delay=0.0, max_delay=0.0)
        interrupted = _InterruptedLineResp([], http.client.IncompleteRead(b"partial"))
        recovered = _FakeResp(
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
            b"data: [DONE]\n\n"
        )
        with patch("urllib.request.urlopen", side_effect=[interrupted, recovered]) as mocked:
            chunks = list(wrapped.stream(USER))
        assert "".join(chunk.delta for chunk in chunks) == "ok"
        assert mocked.call_count == 2

    def test_malformed_json_is_not_retried(self) -> None:
        provider = OpenAICompatibleProvider(
            model="test-model",
            api_key="sk-test",
            base_url="http://localhost:11434/v1",
        )
        wrapped = RetryLLMProvider(provider, max_attempts=3, base_delay=0.0, max_delay=0.0)
        with patch("urllib.request.urlopen", return_value=_FakeResp(b"not-json")) as mocked:
            with pytest.raises(LLMProviderError) as excinfo:
                wrapped.complete(USER)
        assert not isinstance(excinfo.value, RetryableLLMProviderError)
        assert mocked.call_count == 1

    def test_permanent_http_error_is_not_retried(self) -> None:
        provider = OpenAICompatibleProvider(
            model="test-model",
            api_key="sk-test",
            base_url="http://localhost:11434/v1",
        )
        wrapped = RetryLLMProvider(provider, max_attempts=3, base_delay=0.0, max_delay=0.0)
        error = urllib.error.HTTPError(
            "http://localhost:11434/v1/chat/completions",
            400,
            "Bad Request",
            {"Content-Type": "application/json"},
            io.BytesIO(b'{"error":"bad request"}'),
        )
        with patch("urllib.request.urlopen", side_effect=error) as mocked:
            with pytest.raises(LLMProviderError) as excinfo:
                wrapped.complete(USER)
        assert not isinstance(excinfo.value, RetryableLLMProviderError)
        assert mocked.call_count == 1

    def test_retry_after_header_is_parsed_and_honored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = OpenAICompatibleProvider(
            model="test-model",
            api_key="sk-test",
            base_url="http://localhost:11434/v1",
        )
        error = urllib.error.HTTPError(
            "http://localhost:11434/v1/chat/completions",
            429,
            "Too Many Requests",
            {"Retry-After": "7"},
            io.BytesIO(b'{"error":"rate limited"}'),
        )
        with patch("urllib.request.urlopen", side_effect=error):
            with pytest.raises(RetryableLLMProviderError) as excinfo:
                provider.complete(USER)
        assert excinfo.value.retry_after == 7.0

        sleeps: list[float] = []
        monkeypatch.setattr(time, "sleep", sleeps.append)

        class _RateLimitedOnce:
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, messages: t.Any, **kwargs: t.Any) -> LLMResponse:
                self.calls += 1
                if self.calls == 1:
                    raise RetryableLLMProviderError("rate limited", retry_after=4.0)
                return LLMResponse(content="ok")

        wrapped = RetryLLMProvider(
            _RateLimitedOnce(),
            max_attempts=2,
            base_delay=100.0,
            max_delay=10.0,
            jitter=False,
        )
        assert wrapped.complete(USER).content == "ok"
        assert sleeps == [4.0]

    def test_retry_after_http_date_and_max_delay_cap(self) -> None:
        provider = OpenAICompatibleProvider(
            model="test-model",
            api_key="sk-test",
            base_url="http://localhost:11434/v1",
        )
        when = datetime.now(timezone.utc) + timedelta(seconds=30)
        error = urllib.error.HTTPError(
            "http://localhost:11434/v1/chat/completions",
            503,
            "Service Unavailable",
            {"Retry-After": email.utils.format_datetime(when, usegmt=True)},
            io.BytesIO(b"{}"),
        )
        with patch("urllib.request.urlopen", side_effect=error):
            with pytest.raises(RetryableLLMProviderError) as excinfo:
                provider.complete(USER)
        assert excinfo.value.retry_after is not None
        assert 0.0 <= excinfo.value.retry_after <= 60.0

        wrapped = RetryLLMProvider(MockLLMProvider(), base_delay=1.0, max_delay=10.0, jitter=False)
        assert wrapped._retry_delay(1, retry_after=50.0) == 10.0
        assert wrapped._retry_delay(1, retry_after=-5.0) == 0.0


class TestBackoffSafety:
    def test_extreme_attempts_do_not_overflow(self) -> None:
        provider = RetryLLMProvider(MockLLMProvider(), base_delay=0.5, max_delay=5.0, jitter=False)
        assert provider._retry_delay(1025) == 5.0
        assert provider._retry_delay(100_000) == 5.0
        assert provider._retry_delay(1) == 0.5
        assert provider._retry_delay(2) == 1.0

        zero = RetryLLMProvider(MockLLMProvider(), base_delay=0.0, max_delay=5.0, jitter=False)
        assert zero._retry_delay(1025) == 0.0

        tiny = RetryLLMProvider(MockLLMProvider(), base_delay=1e-300, max_delay=1e300, jitter=False)
        assert 0.0 < tiny._retry_delay(10) <= 1e300
        assert tiny._retry_delay(5000) == 1e300

        negative = RetryLLMProvider(
            MockLLMProvider(), base_delay=-1.0, max_delay=-2.0, jitter=False
        )
        assert negative._retry_delay(3) == 0.0

        with pytest.raises(ConfigurationError):
            RetryLLMProvider(MockLLMProvider(), base_delay=float("inf"))

    def test_retry_loop_past_1024_attempts_raises_provider_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _AlwaysFails:
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, messages: t.Any, **kwargs: t.Any) -> LLMResponse:
                self.calls += 1
                raise RetryableLLMProviderError("busy")

        failing = _AlwaysFails()
        monkeypatch.setattr(time, "sleep", lambda _seconds: None)
        provider = RetryLLMProvider(
            failing,
            max_attempts=1030,
            base_delay=0.0,
            max_delay=5.0,
            jitter=False,
        )
        with pytest.raises(RetryableLLMProviderError):
            provider.complete(USER)
        assert failing.calls == 1030


class TestSensitiveLogging:
    def test_retry_warning_does_not_log_raw_exception_text(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        class _Flaky:
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, messages: t.Any, **kwargs: t.Any) -> LLMResponse:
                self.calls += 1
                if self.calls == 1:
                    raise RetryableLLMProviderError("Bearer sk-secret-token upstream body")
                return LLMResponse(content="ok")

        provider = RetryLLMProvider(
            _Flaky(), max_attempts=2, base_delay=0.0, max_delay=0.0, jitter=False
        )
        with caplog.at_level(logging.WARNING, logger="slowfw.ai"):
            assert provider.complete(USER).content == "ok"
        assert "sk-secret-token" not in caplog.text
        assert "upstream body" not in caplog.text
        assert "RetryableLLMProviderError" in caplog.text

    def test_fallback_warning_does_not_log_raw_exception_text(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        class _Failing:
            def complete(self, messages: t.Any, **kwargs: t.Any) -> LLMResponse:
                raise RetryableLLMProviderError("token=sk-secret-token in body")

        fallback = MockLLMProvider(responses=["fallback"])
        provider = RetryLLMProvider(
            _Failing(),
            fallbacks=[fallback],
            max_attempts=1,
            base_delay=0.0,
            max_delay=0.0,
            jitter=False,
        )
        with caplog.at_level(logging.WARNING, logger="slowfw.ai"):
            assert provider.complete(USER).content == "fallback"
        assert "sk-secret-token" not in caplog.text
        assert "falling back" in caplog.text
        assert "RetryableLLMProviderError" in caplog.text

    def test_stream_warning_does_not_log_raw_exception_text(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        class _StreamFail:
            def __init__(self) -> None:
                self.calls = 0

            def stream(self, messages: t.Any, **kwargs: t.Any) -> t.Iterator[LLMChunk]:
                self.calls += 1
                if self.calls == 1:
                    raise RetryableLLMProviderError("secret-stream-body")
                yield LLMChunk(delta="ok")
                yield LLMChunk(finish_reason="stop")

        provider = RetryLLMProvider(
            _StreamFail(), max_attempts=2, base_delay=0.0, max_delay=0.0, jitter=False
        )
        with caplog.at_level(logging.WARNING, logger="slowfw.ai"):
            chunks = list(provider.stream(USER))
        assert "".join(chunk.delta for chunk in chunks) == "ok"
        assert "secret-stream-body" not in caplog.text
        assert "RetryableLLMProviderError" in caplog.text
