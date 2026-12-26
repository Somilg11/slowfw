"""Protocol-neutral LLM provider abstraction with zero runtime dependencies.

Defines clean message/tool/response types plus:

* :class:`MockLLMProvider` -- deterministic scripted provider for tests & evals.
*:class:GeminiProvider` -- native Google Gemini API provider.
*:class:*OpenAIProvider` -- OpenAI-compatible provider.
*:class:`ClaudeProvider` -- Anthropic Claude provider.
*:class:*OllamaProvider` -- Ollama local provider.
*:class:*LlamaProvider` -- Meta Llama provider.
*:class:*MistralProvider`  -- Mistral provider.
*:class:*CohereProvider` -- Cohere provider.
*:class:*GrokProvider`  -- Grok provider.
*:class:*DeepSeekProvider` -- DeepSeek provider.