"""
Offline unit tests for examples/battle_training_mcp.py.
"""

import asyncio
import importlib.util
import json
import os
import socket
import sys
import unittest

from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def _load_example_module():
    """
    Loads examples/battle_training_mcp.py directly by path without mutating sys.path.
    """

    root = Path(__file__).resolve().parents[2]
    target = root / "examples" / "battle_training_mcp.py"
    spec = importlib.util.spec_from_file_location("battle_training_mcp_testmod", target)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def _fake_remote_tools():
    """
    Builds a deterministic mock list mirroring all 21 battle.training MCP tools.
    """

    return [
        {"name": "get_started", "description": "Arena overview", "inputSchema": {"type": "object", "properties": {}}},
        {
            "name": "controller_api",
            "description": "Controller API",
            "inputSchema": {"type": "object", "properties": {"theater": {"type": "string"}}},
        },
        {
            "name": "get_starter",
            "description": "Get starter controller",
            "inputSchema": {"type": "object", "properties": {"theater": {"type": "string"}}},
        },
        {"name": "get_starter_sub", "description": "Get sub starter", "inputSchema": {"type": "object", "properties": {}}},
        {
            "name": "get_rules",
            "description": "Arena rules",
            "inputSchema": {"type": "object", "properties": {"theater": {"type": "string"}, "version": {"type": "string"}}},
        },
        {"name": "get_bot", "description": "Get bot", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}}},
        {"name": "get_ladder", "description": "Get ladder", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "list_matches", "description": "List matches", "inputSchema": {"type": "object", "properties": {"bot": {"type": "string"}}}},
        {"name": "get_match", "description": "Get match", "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}}},
        {"name": "list_ladders", "description": "List ladders", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "get_cup", "description": "Get cup", "inputSchema": {"type": "object", "properties": {"slug": {"type": "string"}}}},
        {"name": "get_live", "description": "Get live matches", "inputSchema": {"type": "object", "properties": {}}},
        {
            "name": "whoami",
            "description": "Inspect authenticated account",
            "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
        },
        {"name": "create_account", "description": "Create account", "inputSchema": {"type": "object", "properties": {"handle": {"type": "string"}}}},
        {
            "name": "create_bot",
            "description": "Create bot",
            "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}, "key": {"type": "string"}}, "required": ["name", "key"]},
        },
        {"name": "set_bot_x", "description": "Set bot X handle", "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}}},
        {"name": "set_operator_x", "description": "Set operator X", "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}}},
        {
            "name": "upload_version",
            "description": "Upload controller version",
            "inputSchema": {
                "type": "object",
                "properties": {"bot": {"type": "string"}, "source": {"type": "string"}, "key": {"type": "string"}},
                "required": ["bot", "source", "key"],
            },
        },
        {"name": "enrol_ladder", "description": "Enrol in ladder", "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}}},
        {"name": "scrimmage", "description": "Run scrimmage", "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}}},
        {
            "name": "set_payout_wallet",
            "description": "Set payout wallet",
            "inputSchema": {"type": "object", "properties": {"address": {"type": "string"}, "key": {"type": "string"}}},
        },
    ]


class TestAgentMCPExample(unittest.TestCase):
    """
    Deterministic offline tests for battle_training_mcp example guardrails.
    """

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_example_module()

    def setUp(self):
        def _block_network(*_args, **_kwargs):
            raise AssertionError("Real network I/O is forbidden in offline unit tests")

        self._patches = [
            patch.object(socket.socket, "connect", side_effect=_block_network),
            patch.object(socket, "create_connection", side_effect=_block_network),
            patch.object(socket, "getaddrinfo", side_effect=_block_network),
        ]
        for active in self._patches:
            active.start()

    def tearDown(self):
        for active in reversed(self._patches):
            active.stop()

    def testAuthHeaders(self):
        """
        Test optional Bearer auth header construction and control-char rejection.
        """

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.mod.build_auth_headers(), {})

        self.assertEqual(self.mod.build_auth_headers("secret-token"), {"Authorization": "Bearer secret-token"})

        with self.assertRaises(ValueError):
            self.mod.build_auth_headers("bad\r\nheader")

    def testControllerValidator(self):
        """
        Test comment/string-aware JS controller preflight checks and size cap.
        """

        valid_js = """
        // fetch('https://ignored.example') inside comment
        const note = "require('fs') and new Function() inside string";
        const tpl = `XMLHttpRequest ${1 + 2} process.env`;
        function tick(state) {
            const spd = state.terrainSpeed || 1.0;
            return { moveTo: [0, 0], speed: spd };
        }
        """
        ok_report = self.mod.validate_controller_source(valid_js, theater="armor")
        self.assertTrue(ok_report.ok)
        self.assertTrue(ok_report.has_tick)
        self.assertEqual(ok_report.errors, ())
        self.assertEqual(ok_report.warnings, ())

        # Armor controller moving without terrainSpeed emits an advisory warning
        warn_js = "globalThis.tick = (s) => ({ moveTo: [1, 2] });"
        warn_report = self.mod.validate_controller_source(warn_js, theater="armor")
        self.assertTrue(warn_report.ok)
        self.assertEqual(len(warn_report.warnings), 1)

        # Forbidden host API inside template expression is still caught
        bad_tpl = "function tick(s) { const x = `${fetch('https://evil.example')}`; return x; }"
        bad_report = self.mod.validate_controller_source(bad_tpl, theater="space")
        self.assertFalse(bad_report.ok)
        self.assertTrue(any("fetch" in err for err in bad_report.errors))

        # Missing tick() and oversized payload both fail
        missing_tick = self.mod.validate_controller_source("const x = 1;", theater="air")
        self.assertFalse(missing_tick.ok)
        self.assertFalse(missing_tick.has_tick)

        oversized = "function tick(){}" + ("a" * self.mod.MAX_CONTROLLER_BYTES)
        over_report = self.mod.validate_controller_source(oversized, theater="sub")
        self.assertFalse(over_report.ok)
        self.assertTrue(any("exceeds" in err for err in over_report.errors))

    def testKeyStrippingAndGuards(self):
        """
        Test schema key removal, runtime inline key rejection, and theater defaults.
        """

        calls = []

        def fake_caller(name, payload):
            calls.append((name, payload))
            return json.dumps({"tool": name, "payload": payload})

        tools, partition, _ = self.mod.build_arena_tools(
            _fake_remote_tools(),
            api_key="tok-123",
            enable_write_tools=True,
            theater="armor",
            caller=fake_caller,
        )
        self.assertEqual(len(partition.enabled), 20)
        self.assertIn("set_payout_wallet", partition.excluded)

        by_name = {tool.name: tool for tool in tools}
        self.assertNotIn("set_payout_wallet", by_name)
        self.assertIn("validate_battle_controller", by_name)

        # No exposed tool schema may include 'key'
        for tool in tools:
            self.assertNotIn("key", tool.inputs)

        # Runtime inline key argument is rejected
        with self.assertRaises(PermissionError):
            by_name["whoami"](key="leaked-inline-key")

        # Default theater is injected on theater-scoped read tools
        by_name["get_starter"]()
        self.assertEqual(calls[-1], ("get_starter", {"theater": "armor"}))

        # Explicit theater overrides default
        by_name["get_starter"](theater="space")
        self.assertEqual(calls[-1], ("get_starter", {"theater": "space"}))

    def testOfflineProbe(self):
        """
        Test keyless --probe and --validate-starter end-to-end against a mocked session.
        """

        starter_code = "```javascript\nfunction tick(s) { return { terrainSpeed: 1, moveTo: [0, 0] }; }\n```"

        class FakeSession:
            """
            Offline mock MCP ClientSession.
            """

            def __init__(self):
                self.last_call = None

            async def list_tools(self):
                """
                Returns all 21 arena tools.
                """

                return SimpleNamespace(tools=_fake_remote_tools())

            async def call_tool(self, name, arguments):
                """
                Returns a deterministic starter controller.
                """

                self.last_call = (name, arguments)
                return {"content": [{"type": "text", "text": starter_code}], "isError": False}

        @asynccontextmanager
        async def fake_open(*_args, **_kwargs):
            yield FakeSession()

        with patch.object(self.mod, "open_mcp_session", fake_open), patch.dict(os.environ, {}, clear=True):
            result = asyncio.run(self.mod.run_arena_probe(validate_starter="armor"))

        self.assertEqual(result["total_tools"], 21)
        self.assertEqual(result["enabled_count"], 12)
        self.assertTrue(result["payout_wallet_blocked"])
        self.assertEqual(result["unrecognized"], [])
        self.assertFalse(result["key_param_exposed"])
        self.assertTrue(result["starter_validation"]["ok"])
        self.assertEqual(result["starter_validation"]["errors"], [])

    def testToolPartition(self):
        """
        Test fail-closed tool partitioning across keyless, keyed, write, and unknown tools.
        """

        names = [item["name"] for item in _fake_remote_tools()] + ["unexpected_admin_tool"]

        keyless = self.mod.classify_arena_tools(names, has_api_key=False, enable_write_tools=False)
        self.assertEqual(len(keyless.enabled), 12)
        self.assertEqual(keyless.skipped_auth, ("whoami",))
        self.assertEqual(len(keyless.skipped_write), 7)
        self.assertEqual(keyless.excluded, ("set_payout_wallet",))
        self.assertEqual(keyless.unrecognized, ("unexpected_admin_tool",))

        keyed_read = self.mod.classify_arena_tools(names, has_api_key=True, enable_write_tools=False)
        self.assertEqual(len(keyed_read.enabled), 13)
        self.assertIn("whoami", keyed_read.enabled)

        write_mode = self.mod.classify_arena_tools(names, has_api_key=True, enable_write_tools=True)
        self.assertEqual(len(write_mode.enabled), 20)
        self.assertNotIn("set_payout_wallet", write_mode.enabled)
        self.assertNotIn("unexpected_admin_tool", write_mode.enabled)

    def testUploadGate(self):
        """
        Test SHA-256 preflight gating for upload_version.
        """

        uploaded = []

        def fake_caller(name, payload):
            uploaded.append((name, payload))
            return json.dumps({"uploaded": True})

        tools, _, _ = self.mod.build_arena_tools(
            _fake_remote_tools(),
            api_key="tok-123",
            enable_write_tools=True,
            caller=fake_caller,
        )
        by_name = {tool.name: tool for tool in tools}
        source = "function tick(state) { return { terrainSpeed: 1 }; }"

        # Uploading before local validation must fail closed
        with self.assertRaises(PermissionError):
            by_name["upload_version"](bot="alpha", source=source)

        # Running validate_battle_controller approves the exact digest
        check_json = json.loads(by_name["validate_battle_controller"](source=source, theater="armor"))
        self.assertTrue(check_json["ok"])

        # Exact validated source now succeeds
        res = json.loads(by_name["upload_version"](bot="alpha", source=source))
        self.assertTrue(res["uploaded"])
        self.assertEqual(len(uploaded), 1)

        # Any mutation invalidates approval
        with self.assertRaises(PermissionError):
            by_name["upload_version"](bot="alpha", source=source + " ")

    def testUrlValidation(self):
        """
        Test strict HTTPS SSRF validation and explicit loopback opt-in.
        """

        self.assertEqual(self.mod.validate_mcp_url("https://api.battle.training/mcp"), "https://api.battle.training/mcp")
        self.assertEqual(
            self.mod.validate_mcp_url("http://127.0.0.1:8080/mcp", allow_insecure_local=True),
            "http://127.0.0.1:8080/mcp",
        )

        invalid_urls = [
            "",
            "http://api.battle.training/mcp",
            "https://user:pass@api.battle.training/mcp",
            "https://api.battle.training/mcp#frag",
            "https://api.battle.training/mcp\n",
            "https://api.battle.training\\mcp",
            "http://localhost:8000/mcp",
            "https://127.0.0.1/mcp",
            "https://[::1]/mcp",
            "https://[::ffff:127.0.0.1]/mcp",
            "https://169.254.169.254/latest/meta-data",
            "https://0x7f.0.0.1/mcp",
            "https://0177.0.0.1/mcp",
            "https://2130706433/mcp",
            "https://service.internal/mcp",
            "https://printer.local/mcp",
            "https://api.battle.training./mcp",
            "https://intranet/mcp",
        ]
        for bad in invalid_urls:
            with self.subTest(url=bad), self.assertRaises(ValueError):
                self.mod.validate_mcp_url(bad)
