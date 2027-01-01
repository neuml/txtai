"""
MCP API module tests
"""

import asyncio
import hashlib
import json
import os
import tempfile
import unittest

from contextlib import contextmanager, ExitStack
from unittest.mock import patch

from fastapi.testclient import TestClient
from fastmcp import Client, FastMCP

from txtai.api import application
from txtai.api.mcp import stdio

# Configuration for MCP
MCP = """
writable: true
mcp: true

embeddings:
  keyword: true
"""

# Configuration that limits the MCP tools and renames one
TOOLS = """
writable: true
mcp:
  tools: [search, count, delete]
  mcpargs:
    mcp_names:
      count_count_get: total

embeddings:
  keyword: true
"""


# Configuration with the OpenAI and Anthropic compatible chat endpoints enabled
OPENENDED = """
writable: true
mcp: true
openai: true
anthropic: true

embeddings:
  keyword: true
"""


class TestMCP(unittest.TestCase):
    """
    API tests for model context protocol (MCP)
    """

    @staticmethod
    @contextmanager
    def start(token=None, settings=MCP):
        """
        Starts a FastAPI client with the application lifespan running. The MCP service needs the lifespan to manage sessions.

        Args:
            token: optional authorization token
            settings: YAML configuration

        Returns:
            TestClient
        """

        config = os.path.join(tempfile.gettempdir(), "testmcp.yml")

        with open(config, "w", encoding="utf-8") as output:
            output.write(settings)

        env = {"CONFIG": config, "API_CLASS": "txtai.api.API"}
        if token:
            env["TOKEN"] = hashlib.sha256(token.encode("utf-8")).hexdigest()

        with patch.dict(os.environ, env):
            # Create new application and start lifespan
            application.app = application.create()
            with TestClient(application.app) as client:
                yield client

    @classmethod
    def setUpClass(cls):
        """
        Create API client and index on creation of class.
        """

        cls.stack = ExitStack()
        cls.client = cls.stack.enter_context(TestMCP.start())
        cls.index(cls.client)

    @classmethod
    def tearDownClass(cls):
        """
        Stop API client.
        """

        cls.stack.close()

    @staticmethod
    def index(client, headers=None):
        """
        Adds test documents to the index.

        Args:
            client: TestClient
            headers: optional request headers
        """

        data = [{"id": 0, "text": "quartz is a mineral"}, {"id": 1, "text": "the cat sat on the mat"}]
        client.post("add", json=data, headers=headers)
        client.get("index", headers=headers)

    def testAnnotations(self):
        """
        Test that tools are annotated as read-only, writing or destructive
        """

        tools = {tool["name"]: tool.get("annotations") for tool in self.rpc(self.client, "tools/list")["tools"]}

        self.assertEqual(tools["search"], {"readOnlyHint": True})
        self.assertEqual(tools["add"], {"readOnlyHint": False, "destructiveHint": False})
        self.assertEqual(tools["delete"], {"readOnlyHint": False, "destructiveHint": True})
        self.assertEqual(tools["index"], {"readOnlyHint": False, "destructiveHint": True})

    def testAnnotationsOpenended(self):
        """
        Test that endpoints which run configured tasks aren't annotated as read-only
        """

        # Starting a second app replaces the module globals, restore them for the other tests
        previous = (application.app, application.INSTANCE)
        try:
            with TestMCP.start(settings=OPENENDED) as client:
                tools = {tool["name"]: tool.get("annotations") for tool in self.rpc(client, "tools/list")["tools"]}

                self.assertIsNone(tools["v1_chat_completions"])
                self.assertIsNone(tools["v1_messages"])
                self.assertEqual(tools["search"], {"readOnlyHint": True})
        finally:
            application.app, application.INSTANCE = previous

    def testMCP(self):
        """
        Test that the MCP service lists a tool named after each API endpoint
        """

        tools = [tool["name"] for tool in self.rpc(self.client, "tools/list")["tools"]]
        self.assertIn("search", tools)
        self.assertIn("batchsearch", tools)
        self.assertNotIn("search_search_get", tools)

    def testResource(self):
        """
        Test the application description resource
        """

        resources = [resource["uri"] for resource in self.rpc(self.client, "resources/list")["resources"]]
        self.assertEqual(resources, ["txtai://application"])

        result = self.rpc(self.client, "resources/read", {"uri": "txtai://application"})
        description = json.loads(result["contents"][0]["text"])
        self.assertEqual(description["embeddings"]["count"], 2)
        self.assertTrue(description["embeddings"]["sparse"])
        self.assertFalse(description["embeddings"]["content"])
        self.assertEqual(description["workflows"], [])

    def testSearch(self):
        """
        Test that the MCP search tool returns the same results as the REST endpoint
        """

        result = self.rpc(self.client, "tools/call", {"name": "search", "arguments": {"query": "quartz"}})
        self.assertFalse(result["isError"])
        self.assertEqual(result["structuredContent"]["result"], self.client.get("search?query=quartz").json())

    def testStdio(self):
        """
        Test serving the MCP tools of a configuration over stdio
        """

        config = os.path.join(tempfile.gettempdir(), "testmcpstdio.yml")
        with open(config, "w", encoding="utf-8") as output:
            output.write(TOOLS)

        # Keep the API instance of the other tests
        with patch.dict(os.environ, {"CONFIG": config}), patch.object(application, "INSTANCE"), patch.object(FastMCP, "run", autospec=True) as run:
            stdio()

            server, kwargs = run.call_args.args[0], run.call_args.kwargs
            self.assertEqual(kwargs, {"transport": "stdio", "show_banner": False})

            async def session():
                async with Client(server) as client:
                    tools = sorted(tool.name for tool in await client.list_tools())
                    result = await client.call_tool("total", {})
                    description = json.loads((await client.read_resource("txtai://application"))[0].text)
                    return tools, result.structured_content["result"], description

            # Tools use the configured names and selection, and call the API in-process
            tools, total, description = asyncio.run(session())
            self.assertEqual(tools, ["delete", "search", "total"])
            self.assertEqual(total, 0)
            self.assertEqual(description["embeddings"]["count"], 0)

    def testToken(self):
        """
        Test that MCP tool calls are authorized with the caller's token
        """

        headers = {"Authorization": "Bearer secret"}

        with TestMCP.start("secret") as client:
            TestMCP.index(client, headers)

            # Valid token
            result = self.rpc(client, "tools/call", {"name": "search", "arguments": {"query": "quartz"}}, headers)
            self.assertFalse(result["isError"])
            self.assertEqual(result["structuredContent"]["result"], client.get("search?query=quartz", headers=headers).json())

            # Invalid and missing token
            for invalid in [{"Authorization": "Bearer invalid"}, {}]:
                result = self.rpc(client, "tools/call", {"name": "search", "arguments": {"query": "quartz"}}, invalid)
                self.assertTrue(result["isError"])
                self.assertIn("401", result["content"][0]["text"])

    def testToolNames(self):
        """
        Test tool names for nested route paths
        """

        self.assertEqual(application.toolname("/search"), "search")
        self.assertEqual(application.toolname("/v1/chat/completions"), "v1_chat_completions")

    def testTools(self):
        """
        Test that only the configured tools are exposed and that configured names take precedence
        """

        with TestMCP.start(settings=TOOLS) as client:
            TestMCP.index(client)

            tools = sorted(tool["name"] for tool in self.rpc(client, "tools/list")["tools"])
            self.assertEqual(tools, ["delete", "search", "total"])

            # Endpoints that aren't MCP tools still work over REST
            self.assertEqual(client.post("add", json=[{"id": 2, "text": "rock"}]).status_code, 200)

            # Renamed tool
            result = self.rpc(client, "tools/call", {"name": "total", "arguments": {}})
            self.assertFalse(result["isError"])
            self.assertEqual(result["structuredContent"]["result"], client.get("count").json())

    def rpc(self, client, method, params=None, headers=None):
        """
        Runs a MCP JSON-RPC method over streamable HTTP.

        Args:
            client: TestClient
            method: JSON-RPC method
            params: method parameters
            headers: optional request headers

        Returns:
            JSON-RPC result
        """

        headers = {**(headers if headers else {}), "Accept": "application/json, text/event-stream"}

        # Start session
        initialize = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1.0"}}
        response = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": initialize}, headers=headers)
        self.assertEqual(response.status_code, 200)

        headers["mcp-session-id"] = response.headers["mcp-session-id"]
        client.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"}, headers=headers)

        # Run method
        response = client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": method, "params": params if params else {}}, headers=headers)
        self.assertEqual(response.status_code, 200)

        return self.parse(response)["result"]

    def parse(self, response):
        """
        Parses a JSON or server-sent events response.

        Args:
            response: HTTP response

        Returns:
            JSON-RPC message
        """

        if response.headers["content-type"].startswith("text/event-stream"):
            data = [line[len("data:") :].strip() for line in response.text.splitlines() if line.startswith("data:")]
            return json.loads(data[-1])

        return response.json()
