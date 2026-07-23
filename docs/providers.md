# Providers

Cyra includes native adapters for OpenAI Responses, Anthropic Messages, Gemini
generateContent, Cohere v2 Chat, and Ollama. DeepSeek, Mistral, Groq, OpenRouter,
LM Studio, and custom gateways use the OpenAI-compatible adapter.

Provider adapters implement four methods:

```python
complete(request)
complete_async(request)
stream(request)
stream_async(request)
```

Every adapter returns `AIResponse` or `StreamChunk` and maps authentication,
rate-limit, timeout, HTTP, and malformed-response failures into Cyra's exception
hierarchy.

