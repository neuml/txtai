# Anthropic-compatible API

The API can be configured to serve an Anthropic Messages API-compatible endpoint as shown below.

```yaml
anthropic: True
```

This adds a `/v1/messages` route. The `model` parameter selects what runs, the same as with the [OpenAI-compatible API](../openai): an agent, workflow or pipeline name, `embeddings` for an embeddings search or the default LLM otherwise. The `system` prompt is added as the first message for LLM requests. `max_tokens` sets the generation max length and `stream` returns server-sent events.

Any Anthropic client library can then connect to txtai.

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://localhost:8000", api_key="unused")
message = client.messages.create(
    model="llm",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Tell me about vector search"}]
)

print(message.content[0].text)
```

When the API requires an authorization token, set it with `auth_token` instead of `api_key`. It's sent as the `Authorization: Bearer <token>` header.
