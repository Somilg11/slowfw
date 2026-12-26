"""Protocol-neutral LLM provider abstraction with zero runtime dependencies.

Defines clean message/tool/response types plus:

* :class:`MockLLMProvider` -- deterministic scripted provider for tests & evals.
* :class:`GeminiProvider` -- stdlib ``urllib`` client for the Google Gemini API.
* :class:`OpenAICompatibleProvider` -- stdlib ``urllib`` client supporting
  OpenAI, A