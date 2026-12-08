"""MCP tool structured output tests."""

import time
import unittest
from threading import Thread
from unittest.mock import Mock, patch

import uvicorn
from pydantic import BaseModel

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

from txtai.agent.tool.mcp import MCPTool


class Record(BaseModel):
    """Structured record returned by an MCP tool."""

    result: str


class TestMCPTool(unittest.TestCase):
    """Test MCP result handling with real local transports."""

    def testPlainTextFallback(self):
        """Legacy servers without structured output keep returning text."""
        definition = Mock()
        definition.model_dump.return_value = {"name": "echo", "inputSchema": {}}
        tool = MCPTool("http://example.invalid", definition, "sse")
        result = Mock()
        result.model_dump.return_value = {"content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}], "isError": False}
        with patch.object(MCPTool, "run", return_value=result):
            self.assertEqual(tool(), "one\ntwo")
            result.model_dump.return_value["isError"] = True
            result.model_dump.return_value["structuredContent"] = {"result": "ignored"}
            with self.assertRaisesRegex(RuntimeError, "one"):
                tool()

    def testResultFieldIsPreserved(self):
        """A valid object can use the same schema shape as a generated wrapper."""
        definition = Mock()
        definition.model_dump.return_value = {
            "name": "items",
            "inputSchema": {},
            "outputSchema": {
                "title": "itemsOutput",
                "type": "object",
                "properties": {"result": {"type": "array"}},
                "required": ["result"],
            },
        }
        tool = MCPTool("http://example.invalid", definition, "sse")
        result = Mock()
        result.model_dump.return_value = {"content": [], "isError": False, "structuredContent": {"result": [1, 2]}}
        with patch.object(MCPTool, "run", return_value=result):
            self.assertEqual(tool(), {"result": [1, 2]})
            self.assertEqual(tool.output, "object")

    def testStructuredResults(self):
        """Preserve typed results and legacy text, and continue raising errors."""
        server = MCPServer("test")

        @server.tool()
        def records() -> list[dict]:
            return [{"id": 1}, {"id": 2}]

        @server.tool()
        def record() -> Record:
            return Record(result="value")

        @server.tool()
        def greeting() -> str:
            return "hello"

        @server.tool()
        def fail() -> str:
            raise ValueError("broken")

        for app, path in [(server.streamable_http_app(), "/mcp"), (server.sse_app(), "/sse")]:
            runner = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
            thread = Thread(target=runner.run, daemon=True)
            thread.start()
            try:
                for _ in range(200):
                    if runner.started:
                        break
                    time.sleep(0.05)
                self.assertTrue(runner.started)
                port = runner.servers[0].sockets[0].getsockname()[1]
                tools = {tool.name: tool for tool in MCPTool.load(f"http://127.0.0.1:{port}{path}")}
                self.assertEqual(tools["records"].output, "object")
                self.assertEqual(tools["record"].output, "object")
                self.assertEqual(tools["greeting"].output, "string")
                self.assertEqual(tools["records"](), {"result": [{"id": 1}, {"id": 2}]})
                self.assertEqual(tools["record"](), {"result": "value"})
                self.assertEqual(tools["greeting"](), "hello")
                with self.assertRaises(RuntimeError):
                    tools["fail"]()
            finally:
                runner.should_exit = True
                thread.join(timeout=10)


if __name__ == "__main__":
    unittest.main()
