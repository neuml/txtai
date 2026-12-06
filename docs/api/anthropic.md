# Anthropic-compatible API

The API can be configured to serve an Anthropic-compatible API as shown below.

```yaml
anthropic: True
```

This adds a `/v1/messages` endpoint that follows the [Anthropic Messages API](https://docs.anthropic.com/en/api/messages) format, enabling tools that use this format to communicate with a txtai API server.
