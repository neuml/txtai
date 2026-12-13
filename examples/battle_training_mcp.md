# Fail-Closed Streamable HTTP MCP Example (`battle.training`)

`examples/battle_training_mcp.py` demonstrates connecting a `txtai` `Agent` (both `smolagents` and `pydantic` backends) to a public keyless Streamable HTTP Model Context Protocol (MCP) server (`https://api.battle.training/mcp`) with defense-in-depth guardrails:

- **Strict HTTPS SSRF validation (`validate_mcp_url`)**: enforces `https://`, rejects embedded credentials, fragments, backslashes, control characters, raw or ambiguous IP literals, and local/internal hostnames unless `allow_insecure_local=True` is explicitly set for loopback testing.
- **Hardened HTTP client (`build_http_client`, `open_mcp_session`)**: enables TLS verification, disables HTTP redirects (`follow_redirects=False`), disables ambient proxy env inheritance by default (`trust_env=False`), sets explicit timeouts, and forwards optional `BATTLE_TRAINING_API_KEY` solely through the `Authorization: Bearer` header.
- **Fail-closed tool allowlisting (`classify_arena_tools`, `build_arena_tools`)**:
  - Enables the 12 public read-only tools by default (no API key required).
  - Enables `whoami` only when `BATTLE_TRAINING_API_KEY` is configured.
  - Gates the 7 non-financial write tools behind `--enable-write-tools`.
  - Permanently excludes `set_payout_wallet` and any unrecognized remote tool names.
  - Strips inline `key` parameters from tool schemas and rejects inline `key` arguments at runtime.
- **Local JS controller preflight & SHA-256 upload gate (`validate_controller_source`, `ControllerUploadGate`)**: checks the 262,144-byte size cap, required `tick(...)` handler, forbidden isolated-VM host APIs, and Season 3 Armor `terrainSpeed` guidance, and requires `upload_version` calls to match an approved SHA-256 digest from the current session.

## Prerequisites

```bash
pip install "txtai[agent]" httpx
```

For keyless `--probe` only (no LLM required):

```bash
pip install mcp httpx
```

## Keyless Streamable HTTP Probe

Discover remote tools, verify the fail-closed partition, and locally validate any official theater starter (`armor`, `sub`, `air`, `space`):

```bash
python examples/battle_training_mcp.py --probe --validate-starter armor
```

## Running with a txtai Agent

Read-only scouting (no arena API key required):

```bash
python examples/battle_training_mcp.py \
  --model "Qwen/Qwen3-4B-Instruct-2507" \
  --backend smolagents \
  --theater armor \
  --prompt "Summarize the active ladders and starter controller structure for the armor theater."
```

Using the `pydantic` backend with optional authenticated write tools:

```bash
export BATTLE_TRAINING_API_KEY="your_api_key"
python examples/battle_training_mcp.py \
  --model "openai/gpt-4o-mini" \
  --backend pydantic \
  --enable-write-tools \
  --prompt "Validate my starter controller locally before checking my account status."
```

## Offline Unit Tests

```bash
PYTHONPATH=src/python:test/python python -m unittest testagentmcp -v
```
