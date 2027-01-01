"""AI-first primitives for generative, agentic, and tool-calling applications."""

from __future__ import annotations

from .agent import Agent, AgentEvent, AgentRunResult, AgentStep, InMemoryStore, MemoryStore
from .providers import (
    LLMChunk,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    Message,
    MockLLMProvider,
    OpenAICompatibleProvider,
    RetryableLLMProviderError,
    RetryLLMProvider,
    TokenBudget,
    ToolCall,
    Usage,
)
from .schema import (
    FunctionSchema,
    ParamSchema,
    coerce_tool_args,
    extract_json_block,
    parse_docstring_params,
    parse_structured_output,
    schema_from_callable,
)
from .tools import Tool, ToolAnnotations, ToolRegistry, ToolResult, tool

__all__ = [
    "Agent",
    "AgentEvent",
    "AgentRunResult",
    "AgentStep",
    "FunctionSchema",
    "InMemoryStore",
    "LLMChunk",
    "LLMProvider",
    "LLMProviderError",
    "LLMResponse",
    "MemoryStore",
    "Message",
    "MockLLMProvider",
    "OpenAICompatibleProvider",
    "ParamSchema",
    "RetryLLMProvider",
    "RetryableLLMProviderError",
    "TokenBudget",
    "Tool",
    "ToolAnnotations",
    "ToolCall",
    "ToolRegistry",
    "ToolResult",
    "Usage",
    "coerce_tool_args",
    "extract_json_block",
    "parse_docstring_params",
    "parse_structured_output",
    "schema_from_callable",
    "tool",
]
