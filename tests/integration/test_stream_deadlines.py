from __future__ import annotations

import asyncio

from slowfw.ai.agent import Agent
from slowfw.ai.providers import LLMChunk, LLMResponse, Usage


class _AcquireStallProvider:
    """astream is a coroutine that stalls before returning an async iterator."""

    def complete(self, messages, **kwargs):
        return LLMResponse(content="fallback", finish_reason="stop", usage=Usage())

    async def astream(self, messages, **kwargs):
        await asyncio.sleep(5)
        return None


class _IterStallProvider:
    """astream yields one chunk, then stalls forever."""

    def complete(self, messages, **kwargs):
        return LLMResponse(content="fallback", finish_reason="stop", usage=Usage())

    async def astream(self, messages, **kwargs):
        yield LLMChunk(delta="first ")
        await asyncio.sleep(5)
        yield LLMChunk(delta="never", finish_reason="stop")


def test_stream_deadline_covers_stream_acquisition() -> None:
    agent = Agent(
        name="acquire-stall",
        provider=_AcquireStallProvider(),
        stream_deadline_seconds=0.05,
    )
    result = agent.run_sync("hi")
    assert result.status == "timeout"


def test_stream_deadline_covers_stream_iteration() -> None:
    agent = Agent(
        name="iter-stall",
        provider=_IterStallProvider(),
        stream_deadline_seconds=0.05,
    )
    result = agent.run_sync("hi")
    assert result.status == "timeout"
    assert result.raw_text == "first "
