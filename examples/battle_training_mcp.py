"""
Fail-closed Streamable HTTP MCP example for battle.training with txtai Agents.

Connects txtai's Agent and Tool interfaces to the public Streamable HTTP MCP endpoint
``https://api.battle.training/mcp`` with:

- Strict HTTPS endpoint validation (rejects credentials, fragments, control chars,
  raw IP literals, and local/internal hostnames unless explicitly opted in for loopback).
- Hardened HTTP transport (TLS verification enabled, redirects disabled, explicit
  timeouts, trust_env disabled by default, optional Bearer token from
  ``BATTLE_TRAINING_API_KEY``).
- Least-privilege tool partitioning:
  - 12 public read-only tools enabled by default (no API key required).
  - ``whoami`` enabled only when ``BATTLE_TRAINING_API_KEY`` is configured.
  - 7 non-financial write tools gated behind ``--enable-write-tools``.
  - ``set_payout_wallet`` and any unrecognized remote tools permanently excluded.
  - Inline ``key`` arguments stripped from tool schemas and refused at runtime.
- Deterministic comment- and string-aware JavaScript controller preflight validator
  and SHA-256 upload gate for ``upload_version``.
- Keyless ``--probe`` (and ``--validate-starter {armor,sub,air,space}``) mode that runs
  without any LLM or arena API keys, plus full ``txtai.Agent`` execution mode.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import inspect
import ipaddress
import json
import os
import re
import sys

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

try:
    import httpx
except ImportError:  # pragma: no cover - optional runtime fallback
    httpx = None  # type: ignore[assignment]

try:
    from txtai.agent.tool import Tool as _TxtaiTool
except ImportError:

    class _TxtaiTool:  # type: ignore[no-redef]
        """
        Minimal fallback matching txtai.agent.tool.Tool when running standalone.
        """

        name: str
        description: str
        inputs: dict[str, Any]
        output: str

        def __init__(self) -> None:
            for attr, expected in [("name", str), ("description", str), ("inputs", dict), ("output", str)]:
                value = getattr(self, attr, None)
                if not isinstance(value, expected):
                    raise TypeError(f"Attribute {attr} should have type {expected.__name__}, got {type(value).__name__} instead.")

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            if len(args) == 1 and not kwargs and isinstance(args[0], dict) and all(k in self.inputs for k in args[0]):
                args, kwargs = (), args[0]
            return self.forward(*args, **kwargs)

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            """
            Executes the tool.
            """

            raise NotImplementedError


DEFAULT_MCP_URL = "https://api.battle.training/mcp"
MAX_CONTROLLER_BYTES = 262_144
VALID_THEATERS: frozenset[str] = frozenset({"armor", "sub", "air", "space"})
THEATER_SCOPED_TOOLS: frozenset[str] = frozenset({"controller_api", "get_starter", "get_rules"})

PUBLIC_READ_TOOLS: frozenset[str] = frozenset(
    {
        "get_started",
        "controller_api",
        "get_starter",
        "get_starter_sub",
        "get_rules",
        "get_bot",
        "get_ladder",
        "list_matches",
        "get_match",
        "list_ladders",
        "get_cup",
        "get_live",
    }
)

AUTH_READ_TOOLS: frozenset[str] = frozenset({"whoami"})

WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "create_account",
        "create_bot",
        "set_bot_x",
        "set_operator_x",
        "upload_version",
        "enrol_ladder",
        "scrimmage",
    }
)

EXCLUDED_TOOLS: frozenset[str] = frozenset({"set_payout_wallet"})

ALL_KNOWN_TOOLS: frozenset[str] = PUBLIC_READ_TOOLS | AUTH_READ_TOOLS | WRITE_TOOLS | EXCLUDED_TOOLS

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
_DISALLOWED_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".home.arpa",
    ".lan",
)
_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_CONTROL_SPACE_RE = re.compile(r"[\x00-\x20\x7f]")
_AMBIGUOUS_IPV4_RE = re.compile(r"^(?:0x[0-9a-f]+|0[0-7]+|\d+)$", re.IGNORECASE)

_TICK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bfunction\s+tick\s*\("),
    re.compile(r"\b(?:const|let|var)\s+tick\s*="),
    re.compile(r"\bglobalThis\.tick\s*="),
    re.compile(r"(?:^|[;,{\s])tick\s*=\s*(?:async\s+)?(?:function\b|\(|[A-Za-z_$][\w$]*\s*=>)"),
    re.compile(r"(?:^|[,{\s])tick\s*:\s*(?:async\s+)?(?:function\b|\(|[A-Za-z_$][\w$]*\s*=>)"),
    re.compile(r"(?:^|[;{\s])(?:async\s+)?tick\s*\([^)]*\)\s*\{"),
)

_FORBIDDEN_APIS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("fetch", re.compile(r"\bfetch\s*\(")),
    ("XMLHttpRequest", re.compile(r"\bXMLHttpRequest\b")),
    ("WebSocket", re.compile(r"\bWebSocket\b")),
    ("require", re.compile(r"\brequire\s*\(")),
    ("dynamic import", re.compile(r"\bimport\s*\(")),
    ("process", re.compile(r"\bprocess\s*\.")),
    ("eval", re.compile(r"\beval\s*\(")),
    ("Function constructor", re.compile(r"\bnew\s+Function\b")),
)

_TERRAIN_SPEED_RE = re.compile(r"\bterrainSpeed\b")
_ARMOR_MOVEMENT_RE = re.compile(r"\b(?:moveTo|waypoint|speed|velocity)\b")


@dataclass(frozen=True)
class ToolPartition:
    """
    Fail-closed partition of tools advertised by the remote MCP server.
    """

    enabled: tuple[str, ...]
    skipped_auth: tuple[str, ...]
    skipped_write: tuple[str, ...]
    excluded: tuple[str, ...]
    unrecognized: tuple[str, ...]


@dataclass(frozen=True)
class ControllerCheck:
    """
    Deterministic preflight validation report for a battle.training JS controller.
    """

    ok: bool
    theater: str
    byte_size: int
    sha256: str
    has_tick: bool
    errors: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """
        Converts the validation report to a JSON-serializable dictionary.
        """

        return {
            "ok": self.ok,
            "theater": self.theater,
            "byte_size": self.byte_size,
            "sha256": self.sha256,
            "has_tick": self.has_tick,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


class ControllerUploadGate:
    """
    Enforces that upload_version only accepts controller source whose exact SHA-256
    digest passed local preflight validation during the current session.
    """

    def __init__(self) -> None:
        self._approved: dict[str, ControllerCheck] = {}

    def record(self, report: ControllerCheck) -> None:
        """
        Approves the controller SHA-256 digest when validation succeeded.
        """

        if report.ok:
            self._approved[report.sha256] = report

    def is_approved(self, source: str) -> bool:
        """
        Returns True if the exact source digest was approved in this session.
        """

        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        return digest in self._approved

    def require_approved(self, source: str) -> str:
        """
        Verifies that source passed local preflight before upload_version runs.
        """

        if not isinstance(source, str) or not source.strip():
            raise ValueError("upload_version requires a non-empty JavaScript 'source' string")
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if digest not in self._approved:
            raise PermissionError(
                "upload_version blocked: run validate_battle_controller on this exact "
                f"controller source before uploading (sha256={digest[:12]}...)."
            )
        return digest


def _is_ip_or_ambiguous(host: str) -> bool:
    """
    Returns True if host is an IPv4/IPv6 literal or ambiguous integer/octal/hex IPv4 form.
    """

    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass

    labels = host.split(".")
    if labels and all(_AMBIGUOUS_IPV4_RE.fullmatch(label) for label in labels):
        return True

    return False


def _validate_public_host(host: str, scheme: str) -> None:
    """
    Validates that a non-loopback MCP endpoint uses HTTPS and a public DNS hostname.
    """

    if scheme != "https":
        raise ValueError(f"Remote MCP URL must use https:// (got '{scheme}')")
    if host.endswith("."):
        raise ValueError("MCP hostname must not have a trailing dot")
    if _is_ip_or_ambiguous(host):
        raise ValueError(f"Raw or ambiguous IP literal is not permitted: '{host}'")
    if any(host.endswith(suffix) for suffix in _DISALLOWED_SUFFIXES):
        raise ValueError(f"Local or internal MCP hostname is not permitted: '{host}'")

    labels = host.split(".")
    if len(labels) < 2 or any(not _DNS_LABEL_RE.fullmatch(label) for label in labels):
        raise ValueError(f"MCP hostname must be a valid public DNS name: '{host}'")


def validate_mcp_url(url: str, *, allow_insecure_local: bool = False) -> str:
    """
    Validates a Streamable HTTP MCP URL with strict SSRF and scheme guardrails.

    Args:
        url: remote MCP server endpoint
        allow_insecure_local: allow http:// on explicit loopback hosts for local tests only

    Returns:
        normalized URL string
    """

    if not isinstance(url, str) or not url:
        raise ValueError("MCP URL must be a non-empty string")
    if _CONTROL_SPACE_RE.search(url) or "\\" in url:
        raise ValueError("MCP URL must not contain whitespace, control characters, or backslashes")

    parsed = urlsplit(url)
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("MCP URL must not include embedded credentials")
    if parsed.fragment:
        raise ValueError("MCP URL must not include URL fragments")

    # Reject explicit invalid ports early.
    _ = parsed.port

    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("MCP URL must include a hostname")

    if host in _LOOPBACK_HOSTS:
        if not allow_insecure_local:
            raise ValueError(f"Loopback MCP host '{host}' requires allow_insecure_local=True")
        if scheme not in {"http", "https"}:
            raise ValueError("Loopback MCP URL must use http:// or https://")
        return url

    _validate_public_host(host, scheme)
    return url


def classify_arena_tools(
    tool_names: Sequence[str],
    *,
    has_api_key: bool = False,
    enable_write_tools: bool = False,
) -> ToolPartition:
    """
    Partitions remote battle.training tools using a fail-closed allowlist.
    """

    enabled: list[str] = []
    skipped_auth: list[str] = []
    skipped_write: list[str] = []
    excluded: list[str] = []
    unrecognized: list[str] = []

    seen: set[str] = set()
    for name in tool_names:
        if name in seen:
            continue
        seen.add(name)

        if name in EXCLUDED_TOOLS:
            excluded.append(name)
        elif name in PUBLIC_READ_TOOLS:
            enabled.append(name)
        elif name in AUTH_READ_TOOLS:
            if has_api_key:
                enabled.append(name)
            else:
                skipped_auth.append(name)
        elif name in WRITE_TOOLS:
            if enable_write_tools:
                enabled.append(name)
            else:
                skipped_write.append(name)
        else:
            unrecognized.append(name)

    return ToolPartition(
        enabled=tuple(enabled),
        skipped_auth=tuple(skipped_auth),
        skipped_write=tuple(skipped_write),
        excluded=tuple(excluded),
        unrecognized=tuple(unrecognized),
    )


def strip_key_from_schema(schema: Mapping[str, Any] | None) -> dict[str, Any]:
    """
    Returns a deep copy of an MCP inputSchema with any inline 'key' parameter removed.
    """

    cleaned: dict[str, Any] = copy.deepcopy(dict(schema)) if schema else {"type": "object", "properties": {}}
    props = cleaned.get("properties")
    if isinstance(props, dict) and "key" in props:
        props.pop("key", None)
    required = cleaned.get("required")
    if isinstance(required, list) and "key" in required:
        cleaned["required"] = [item for item in required if item != "key"]
    return cleaned


def _schema_to_inputs(schema: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """
    Converts an MCP JSON schema to txtai's Tool.inputs mapping without 'key'.
    """

    cleaned = strip_key_from_schema(schema)
    required = set(cleaned.get("required") or [])
    inputs: dict[str, dict[str, Any]] = {}
    for name, param in (cleaned.get("properties") or {}).items():
        entry = {"type": "any", "description": "see tool description", **param}
        if name not in required:
            entry["nullable"] = True
        inputs[name] = entry
    return inputs


def _consume_comment(source: str, idx: int, out: list[str]) -> int:
    """
    Consumes a line (`//`) or block (`/* ... */`) JS comment.
    """

    length = len(source)
    if source[idx + 1] == "/":
        idx += 2
        while idx < length and source[idx] != "\n":
            idx += 1
        out.append(" ")
        return idx

    idx += 2
    while idx + 1 < length and not (source[idx] == "*" and source[idx + 1] == "/"):
        if source[idx] == "\n":
            out.append("\n")
        idx += 1
    out.append(" ")
    return min(idx + 2, length)


def _consume_string(source: str, idx: int, out: list[str]) -> int:
    """
    Consumes a single- or double-quoted JS string literal.
    """

    quote = source[idx]
    length = len(source)
    idx += 1
    out.append(" ")
    while idx < length:
        cur = source[idx]
        if cur == "\\":
            idx += 2
            continue
        if cur == quote:
            return idx + 1
        if cur == "\n":
            out.append("\n")
        idx += 1
    return idx


def _strip_js_comments_strings(source: str) -> str:
    """
    Replaces JS comments, string literals, and template literal text with spaces while
    preserving template `${...}` expressions so static checks avoid false positives.
    """

    out: list[str] = []
    length = len(source)
    idx = 0
    depths: list[int] = []

    while idx < length:
        ch = source[idx]
        nxt = source[idx + 1] if idx + 1 < length else ""

        if ch == "/" and nxt in ("/", "*"):
            idx = _consume_comment(source, idx, out)
        elif ch in ("'", '"'):
            idx = _consume_string(source, idx, out)
        elif ch == "`":
            idx = _consume_template(source, idx + 1, out, depths)
        elif depths and ch == "{":
            depths[-1] += 1
            out.append(ch)
            idx += 1
        elif depths and ch == "}":
            if depths[-1] == 0:
                depths.pop()
                out.append(" ")
                idx = _consume_template(source, idx + 1, out, depths)
            else:
                depths[-1] -= 1
                out.append(ch)
                idx += 1
        else:
            out.append(ch)
            idx += 1

    return "".join(out)


def _consume_template(source: str, idx: int, out: list[str], depths: list[int]) -> int:
    """
    Consumes template literal characters until closing backtick or `${` expression.
    """

    length = len(source)
    out.append(" ")
    while idx < length:
        cur = source[idx]
        nxt = source[idx + 1] if idx + 1 < length else ""
        if cur == "\\":
            idx += 2
            continue
        if cur == "`":
            return idx + 1
        if cur == "$" and nxt == "{":
            depths.append(0)
            out.append(" ")
            return idx + 2
        if cur == "\n":
            out.append("\n")
        idx += 1
    return idx


def validate_controller_source(source: str, theater: str = "armor") -> ControllerCheck:
    """
    Runs deterministic local preflight checks on a battle.training JS controller.
    """

    if theater not in VALID_THEATERS:
        raise ValueError(f"Unsupported theater '{theater}'; expected one of {sorted(VALID_THEATERS)}")

    raw_bytes = source.encode("utf-8")
    byte_size = len(raw_bytes)
    digest = hashlib.sha256(raw_bytes).hexdigest()

    errors: list[str] = []
    warnings: list[str] = []

    if byte_size == 0 or not source.strip():
        errors.append("Controller source is empty.")
    if byte_size > MAX_CONTROLLER_BYTES:
        errors.append(f"Controller size {byte_size} bytes exceeds the {MAX_CONTROLLER_BYTES}-byte limit.")

    scrubbed = _strip_js_comments_strings(source)
    has_tick = any(pattern.search(scrubbed) for pattern in _TICK_PATTERNS)
    if not has_tick:
        errors.append("Missing required tick(...) handler declaration.")

    for api_name, pattern in _FORBIDDEN_APIS:
        if pattern.search(scrubbed):
            errors.append(f"Forbidden isolated-VM host API detected: {api_name}.")

    if theater == "armor" and _ARMOR_MOVEMENT_RE.search(scrubbed) and not _TERRAIN_SPEED_RE.search(scrubbed):
        warnings.append("Season 3 Armor controllers moving across terrain should account for terrainSpeed.")

    return ControllerCheck(
        ok=len(errors) == 0,
        theater=theater,
        byte_size=byte_size,
        sha256=digest,
        has_tick=has_tick,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def build_auth_headers(api_key: str | None = None) -> dict[str, str]:
    """
    Constructs HTTP headers with an optional Authorization Bearer token.
    """

    token = (api_key if api_key is not None else os.environ.get("BATTLE_TRAINING_API_KEY", "")).strip()
    if not token:
        return {}
    if _CONTROL_SPACE_RE.search(token):
        raise ValueError("BATTLE_TRAINING_API_KEY must not contain whitespace or control characters")
    return {"Authorization": f"Bearer {token}"}


def build_http_client(
    *,
    api_key: str | None = None,
    timeout: float = 30.0,
    trust_env: bool = False,
) -> Any:
    """
    Builds a hardened httpx.AsyncClient for Streamable HTTP MCP connections.
    """

    if httpx is None:
        raise ImportError("httpx is required for live Streamable HTTP MCP connections")

    headers = build_auth_headers(api_key)
    limits = httpx.Timeout(connect=10.0, read=timeout, write=15.0, pool=10.0)
    return httpx.AsyncClient(
        headers=headers,
        timeout=limits,
        verify=True,
        follow_redirects=False,
        trust_env=trust_env,
    )


def _import_streamable_client() -> tuple[Any, Callable[..., Any]]:
    """
    Imports MCP ClientSession and Streamable HTTP transport across MCP SDK v1 and v2.
    """

    # pylint: disable=import-outside-toplevel
    from mcp import ClientSession

    try:
        from mcp.client.streamable_http import streamable_http_client

        return ClientSession, streamable_http_client
    except ImportError:
        from mcp.client.streamable_http import streamablehttp_client

        return ClientSession, streamablehttp_client


@asynccontextmanager
async def open_mcp_session(
    url: str = DEFAULT_MCP_URL,
    *,
    api_key: str | None = None,
    timeout: float = 30.0,
    allow_insecure_local: bool = False,
    trust_env: bool = False,
) -> AsyncIterator[Any]:
    """
    Opens a validated, hardened Streamable HTTP MCP ClientSession.
    """

    safe_url = validate_mcp_url(url, allow_insecure_local=allow_insecure_local)
    session_cls, transport_fn = _import_streamable_client()
    params = inspect.signature(transport_fn).parameters

    if "http_client" in params:
        async with build_http_client(api_key=api_key, timeout=timeout, trust_env=trust_env) as client:
            async with transport_fn(safe_url, http_client=client) as streams:
                async with session_cls(streams[0], streams[1]) as session:
                    await session.initialize()
                    yield session
    else:
        headers = build_auth_headers(api_key)
        kwargs: dict[str, Any] = {"headers": headers or None}
        if "timeout" in params:
            kwargs["timeout"] = timeout
        async with transport_fn(safe_url, **kwargs) as streams:
            async with session_cls(streams[0], streams[1]) as session:
                await session.initialize()
                yield session


def _extract_tool_text(result: Any) -> str:
    """
    Extracts normalized text or JSON string from an MCP CallToolResult.
    """

    dumped = result.model_dump(by_alias=True) if hasattr(result, "model_dump") else dict(result)
    blocks = dumped.get("content") or []
    text = "\n".join(block.get("text", "") for block in blocks if isinstance(block, dict) and block.get("type") == "text")
    if dumped.get("isError"):
        raise RuntimeError(text or "MCP tool execution failed")
    structured = dumped.get("structuredContent")
    if structured is not None:
        return json.dumps(structured, sort_keys=True)
    return text


def _run_sync(coro_fn: Callable[[], Any]) -> Any:
    """
    Runs an async coroutine safely whether or not the caller has an active event loop.
    """

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro_fn()).result()


class ArenaMCPTool(_TxtaiTool):
    """
    Fail-closed txtai Tool wrapper around a single allowlisted battle.training MCP tool.
    """

    # pylint: disable=too-many-arguments
    def __init__(
        self,
        url: str,
        name: str,
        description: str,
        input_schema: Mapping[str, Any],
        *,
        api_key: str | None = None,
        theater: str | None = None,
        allow_insecure_local: bool = False,
        upload_gate: ControllerUploadGate | None = None,
        caller: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> None:
        if name in EXCLUDED_TOOLS or name not in ALL_KNOWN_TOOLS:
            raise PermissionError(f"Tool '{name}' is blocked by the fail-closed arena policy")
        if theater is not None and theater not in VALID_THEATERS:
            raise ValueError(f"Unsupported theater '{theater}'")

        self.url = validate_mcp_url(url, allow_insecure_local=allow_insecure_local)
        self.name = name
        self.description = description or name
        self.inputs = _schema_to_inputs(input_schema)
        self.output = "any"
        self.output_type = "any"
        self._api_key = api_key
        self._theater = theater
        self._allow_insecure_local = allow_insecure_local
        self._upload_gate = upload_gate
        self._caller = caller
        super().__init__()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """
        Invokes the allowlisted MCP tool after enforcing runtime key and upload guards.
        """

        if args:
            raise TypeError(f"{self.name} accepts keyword arguments only")
        if "key" in kwargs:
            raise PermissionError("Inline 'key' arguments are forbidden; configure BATTLE_TRAINING_API_KEY instead.")

        payload = dict(kwargs)
        if self._theater and self.name in THEATER_SCOPED_TOOLS and not payload.get("theater"):
            payload["theater"] = self._theater

        if self.name == "upload_version" and self._upload_gate is not None:
            self._upload_gate.require_approved(str(payload.get("source", "")))

        if self._caller is not None:
            return self._caller(self.name, payload)

        async def _call() -> str:
            async with open_mcp_session(
                self.url,
                api_key=self._api_key,
                allow_insecure_local=self._allow_insecure_local,
            ) as session:
                result = await session.call_tool(self.name, payload)
                return _extract_tool_text(result)

        return _run_sync(_call)


class ControllerCheckTool(_TxtaiTool):
    """
    Local txtai Tool that validates JS controller code and approves its SHA-256 for upload.
    """

    def __init__(self, upload_gate: ControllerUploadGate, default_theater: str = "armor") -> None:
        if default_theater not in VALID_THEATERS:
            raise ValueError(f"Unsupported theater '{default_theater}'")
        self.name = "validate_battle_controller"
        self.description = (
            "Validate a battle.training JavaScript controller locally for byte cap, "
            "tick() entry point, and forbidden host APIs before calling upload_version."
        )
        self.inputs = {
            "source": {"type": "string", "description": "JavaScript controller source code"},
            "theater": {
                "type": "string",
                "description": "Arena theater: armor, sub, air, or space",
                "nullable": True,
            },
        }
        self.output = "string"
        self.output_type = "string"
        self._upload_gate = upload_gate
        self._default_theater = default_theater
        super().__init__()

    def forward(self, *args: Any, **kwargs: Any) -> str:
        """
        Runs local controller preflight and records approved digests in the upload gate.
        """

        source = kwargs.get("source", args[0] if args else "")
        theater = kwargs.get("theater") or self._default_theater
        report = validate_controller_source(str(source), theater=str(theater))
        self._upload_gate.record(report)
        return json.dumps(report.to_dict(), sort_keys=True)


def _dump_tool_def(tool_def: Any) -> dict[str, Any]:
    """
    Normalizes an MCP tool object (v1 inputSchema, v2 input_schema, or dict).
    """

    if isinstance(tool_def, Mapping):
        raw = dict(tool_def)
    elif hasattr(tool_def, "model_dump"):
        raw = tool_def.model_dump(by_alias=True)
    else:
        raw = {
            "name": getattr(tool_def, "name", ""),
            "description": getattr(tool_def, "description", ""),
            "inputSchema": getattr(tool_def, "inputSchema", None) or getattr(tool_def, "input_schema", None) or {},
        }
    schema = raw.get("inputSchema") or raw.get("input_schema") or {"type": "object", "properties": {}}
    return {
        "name": str(raw.get("name", "")),
        "description": str(raw.get("description") or raw.get("name") or ""),
        "inputSchema": schema,
    }


def build_arena_tools(
    remote_tools: Sequence[Any],
    *,
    url: str = DEFAULT_MCP_URL,
    api_key: str | None = None,
    enable_write_tools: bool = False,
    theater: str | None = None,
    allow_insecure_local: bool = False,
    caller: Callable[[str, dict[str, Any]], Any] | None = None,
) -> tuple[list[_TxtaiTool], ToolPartition, ControllerUploadGate]:
    """
    Builds fail-closed txtai Tools from discovered MCP tool definitions.
    """

    normalized = [_dump_tool_def(item) for item in remote_tools]
    has_key = bool(build_auth_headers(api_key))
    partition = classify_arena_tools(
        [item["name"] for item in normalized],
        has_api_key=has_key,
        enable_write_tools=enable_write_tools,
    )
    enabled_set = set(partition.enabled)
    gate = ControllerUploadGate()

    tools: list[_TxtaiTool] = []
    for item in normalized:
        if item["name"] not in enabled_set:
            continue
        tools.append(
            ArenaMCPTool(
                url=url,
                name=item["name"],
                description=item["description"],
                input_schema=item["inputSchema"],
                api_key=api_key,
                theater=theater,
                allow_insecure_local=allow_insecure_local,
                upload_gate=gate,
                caller=caller,
            )
        )

    tools.append(ControllerCheckTool(gate, default_theater=theater or "armor"))
    return tools, partition, gate


async def load_arena_tools(
    url: str = DEFAULT_MCP_URL,
    *,
    api_key: str | None = None,
    enable_write_tools: bool = False,
    theater: str | None = None,
    allow_insecure_local: bool = False,
) -> tuple[list[_TxtaiTool], ToolPartition, ControllerUploadGate]:
    """
    Discovers tools from the live Streamable HTTP MCP server and builds txtai Tools.
    """

    async with open_mcp_session(url, api_key=api_key, allow_insecure_local=allow_insecure_local) as session:
        listing = await session.list_tools()
        remote = getattr(listing, "tools", listing)
    return build_arena_tools(
        remote,
        url=url,
        api_key=api_key,
        enable_write_tools=enable_write_tools,
        theater=theater,
        allow_insecure_local=allow_insecure_local,
    )


def _extract_starter_js(text: str) -> str:
    """
    Extracts JavaScript source from a get_starter response (fenced markdown, JSON, or raw JS).
    """

    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            payload = json.loads(stripped)
            for field_name in ("source", "code", "starter", "js"):
                if isinstance(payload.get(field_name), str):
                    return payload[field_name]
        except json.JSONDecodeError:
            pass

    fenced = re.search(r"```(?:javascript|js)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1)
    return text


async def run_arena_probe(
    url: str = DEFAULT_MCP_URL,
    *,
    api_key: str | None = None,
    enable_write_tools: bool = False,
    validate_starter: str | None = None,
    allow_insecure_local: bool = False,
) -> dict[str, Any]:
    """
    Runs a keyless Streamable HTTP discovery probe (and optional starter validation).
    """

    async with open_mcp_session(url, api_key=api_key, allow_insecure_local=allow_insecure_local) as session:
        listing = await session.list_tools()
        remote = list(getattr(listing, "tools", listing))
        tools, partition, _ = build_arena_tools(
            remote,
            url=url,
            api_key=api_key,
            enable_write_tools=enable_write_tools,
            theater=validate_starter,
            allow_insecure_local=allow_insecure_local,
        )

        key_exposed = any("key" in tool.inputs for tool in tools)
        summary: dict[str, Any] = {
            "url": url,
            "total_tools": len(remote),
            "enabled_count": len(partition.enabled),
            "enabled_tools": list(partition.enabled),
            "skipped_auth": list(partition.skipped_auth),
            "skipped_write": list(partition.skipped_write),
            "payout_wallet_blocked": "set_payout_wallet" in partition.excluded,
            "unrecognized": list(partition.unrecognized),
            "key_param_exposed": key_exposed,
        }

        if validate_starter:
            tool_name = "get_starter_sub" if validate_starter == "sub" else "get_starter"
            call_args = {} if tool_name == "get_starter_sub" else {"theater": validate_starter}
            raw_res = await session.call_tool(tool_name, call_args)
            starter_js = _extract_starter_js(_extract_tool_text(raw_res))
            report = validate_controller_source(starter_js, theater=validate_starter)
            summary["starter_validation"] = report.to_dict()

        return summary


def run_arena_agent(
    prompt: str,
    *,
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    backend: str = "smolagents",
    url: str = DEFAULT_MCP_URL,
    api_key: str | None = None,
    enable_write_tools: bool = False,
    theater: str | None = None,
    max_steps: int = 8,
    allow_insecure_local: bool = False,
) -> Any:
    """
    Runs a txtai Agent equipped with fail-closed battle.training Streamable HTTP MCP tools.
    """

    # pylint: disable=import-outside-toplevel
    from txtai import Agent

    tools, _, _ = asyncio.run(
        load_arena_tools(
            url=url,
            api_key=api_key,
            enable_write_tools=enable_write_tools,
            theater=theater,
            allow_insecure_local=allow_insecure_local,
        )
    )
    agent = Agent(backend=backend, model=model, tools=tools, max_steps=max_steps)
    return agent(prompt)


def build_parser() -> argparse.ArgumentParser:
    """
    Builds the CLI argument parser.
    """

    parser = argparse.ArgumentParser(description="Fail-closed battle.training Streamable HTTP MCP example for txtai.")
    parser.add_argument("--url", default=DEFAULT_MCP_URL, help=f"Streamable HTTP MCP URL (default: {DEFAULT_MCP_URL})")
    parser.add_argument("--probe", action="store_true", help="Run keyless tool discovery and policy audit")
    parser.add_argument(
        "--validate-starter",
        choices=sorted(VALID_THEATERS),
        help="Fetch and locally validate the official starter controller during --probe",
    )
    parser.add_argument("--theater", choices=sorted(VALID_THEATERS), help="Default theater for read tools")
    parser.add_argument("--enable-write-tools", action="store_true", help="Opt in to non-financial arena write tools")
    parser.add_argument("--prompt", help="Prompt to run with txtai.Agent")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507", help="LLM model identifier for txtai.Agent")
    parser.add_argument("--backend", choices=("smolagents", "pydantic"), default="smolagents", help="txtai Agent backend")
    parser.add_argument("--max-steps", type=int, default=8, help="Maximum agent steps")
    parser.add_argument("--allow-insecure-local", action="store_true", help="Allow http:// loopback URLs for local tests")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    CLI entry point.
    """

    args = build_parser().parse_args(argv)
    if args.probe or not args.prompt:
        report = asyncio.run(
            run_arena_probe(
                url=args.url,
                enable_write_tools=args.enable_write_tools,
                validate_starter=args.validate_starter,
                allow_insecure_local=args.allow_insecure_local,
            )
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    output = run_arena_agent(
        args.prompt,
        model=args.model,
        backend=args.backend,
        url=args.url,
        enable_write_tools=args.enable_write_tools,
        theater=args.theater,
        max_steps=args.max_steps,
        allow_insecure_local=args.allow_insecure_local,
    )
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
