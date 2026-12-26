"""Protocol-neutral LLM provider abstraction with zero runtime dependencies.

Defines clean message/tool/response types plus:

* :class:`MockLLMProvider` -- deterministic scripted provider for tests & evals.
* :class:`GeminiProvider` -- stdlib ``urllib`` client for the Google Gemini API.
* :class:`OpenAICompatibleProvider` -- stdlib ``urllib`` client supporting
  OpenAI, Azure OpenAI, vLLM, Ollama, Groq, LiteLLM, and any compatible API,
  including streaming SSE token deltas.
* :class:`TokenBudget` -- token accounting and budget enforcement helpers.
* :class:`ClaudeProvider` -- Anthropic Claude API provider.
* :class:`OllamaProvider` -- Ollama local LLM provider.
* :class:`LlamaProvider` -- Meta Llama provider.
* :class:`MistralProvider` -- Mistral AI provider.
* :class:`CohereProvider` -- Cohere provider.
* :class:`GroqProvider` -- Groq provider.
* :class:`DeepSeekProvider` -- DeepSeek provider.

This module is the single source of truth for provider implementations.
"""

from __future__ import annotations

import json
import os
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Iterator, Optional, Protocol, runtime_checkable
