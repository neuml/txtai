"""
Agent MCP tool tests
"""

import asyncio
import os
import time
import unittest

from threading import Thread
from unittest.mock import patch

from typing import Literal, Optional

import uvicorn

from pydantic import BaseModel

# MCP 2.x renamed FastMCP to MCPServer
try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

from mcp.types import (
    AudioContent,
    BlobResourceContents,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    ListToolsResult,
    ResourceLink,
    TextContent,
    TextResourceContents,
    Tool as MCPToolSchema,
)
from txtai.agent.pydanticai.tool import PydanticTool
from txtai.agent.smolagents import SmolagentsTool
from txtai.agent.tool import MCPTool, ToolFactory


class TestMCP(unittest.TestCase):
    """
    Agent model context protocol (MCP) tool tests.
    """

    def testToolsMCP(self):
        """
        Test loading and running the tools of a MCP server
        """

        server = mcpserver()

        # pylint: disable=W0612
        @server.tool(description="Sorts values")
        def sort(order: Literal["asc", "desc"], values: list[int], label: Optional[str] = None) -> str:
            return f"{label}: {sorted(values, reverse=order == 'desc')}"

        @server.tool(description="")
        def fail() -> str:
            raise ValueError("broken")

        # Streamable HTTP server and a HTTP+SSE server, which is loaded after streamable HTTP is refused
        for app, path, transport in [(server.streamable_http_app(), "/mcp", "streamable-http"), (server.sse_app(), "/sse", "sse")]:
            with self.subTest(transport=transport), Server(app) as port:
                tools = {tool.name: tool for tool in ToolFactory.create({"tools": [f"http://127.0.0.1:{port}{path}"]})}
                self.assertEqual([tool.transport for tool in tools.values()], [transport, transport])

                # Inputs keep the server's JSON schema, optional inputs are nullable
                sort = tools["sort"]
                self.assertIsInstance(sort, MCPTool)
                self.assertEqual(sort.description, "Sorts values")
                self.assertEqual(sort.inputs["order"]["enum"], ["asc", "desc"])
                self.assertEqual(sort.inputs["values"]["items"], {"type": "integer"})
                self.assertEqual(sort.inputs["label"]["type"], "any")
                self.assertTrue(sort.inputs["label"]["nullable"])
                self.assertNotIn("nullable", sort.inputs["order"])

                # Tools run on the server, errors are raised
                self.assertEqual(sort({"order": "desc", "values": [1, 3, 2], "label": "sorted"}), "sorted: [3, 2, 1]")
                self.assertEqual(tools["fail"].description, "fail")
                with self.assertRaisesRegex(RuntimeError, "Error executing tool fail"):
                    tools["fail"]()

                # Both backends run MCP tools and send the allowed values to the model
                self.assertEqual(SmolagentsTool.create(sort)({"order": "asc", "values": [2, 1]}), "None: [1, 2]")
                schema = PydanticTool.schema(sort.inputs)
                self.assertEqual(schema["properties"]["order"]["enum"], ["asc", "desc"])
                self.assertEqual(schema["properties"]["values"]["items"], {"type": "integer"})
                self.assertEqual(schema["required"], ["order", "values"])

    def testToolsMCPHeaders(self):
        """
        Test loading and running the tools of a MCP server that requires an Authorization header
        """

        server = mcpserver()

        # pylint: disable=W0612
        @server.tool(description="Echoes a value")
        def echo(value: str) -> str:
            return value

        def authorize(app):
            async def asgi(scope, receive, send):
                # Reject HTTP requests without the expected bearer token
                if scope["type"] == "http" and (b"authorization", b"Bearer secret") not in scope["headers"]:
                    await send({"type": "http.response.start", "status": 401, "headers": []})
                    await send({"type": "http.response.body", "body": b"unauthorized"})
                    return

                await app(scope, receive, send)

            return asgi

        for app, path, transport in [(server.streamable_http_app(), "/mcp", "streamable-http"), (server.sse_app(), "/sse", "sse")]:
            with self.subTest(transport=transport), Server(authorize(app)) as port:
                url = f"http://127.0.0.1:{port}{path}"

                # Headers are sent when loading and running tools
                tool = ToolFactory.create({"tools": [{"url": url, "headers": {"Authorization": "Bearer secret"}}]})[0]
                self.assertEqual(tool.transport, transport)
                self.assertEqual(tool({"value": "txtai"}), "txtai")

                # A token is sent as a bearer token, from the configuration or the MCP_TOKEN environment variable
                tool = ToolFactory.create({"tools": [{"url": url, "token": "secret"}]})[0]
                self.assertEqual(tool({"value": "token"}), "token")

                with patch.dict(os.environ, {"MCP_TOKEN": "secret"}):
                    tool = ToolFactory.create({"tools": [{"url": url}]})[0]
                    self.assertEqual(tool({"value": "environment"}), "environment")

                # Loading fails without the header
                with self.assertRaises(Exception):
                    ToolFactory.create({"tools": [url]})

    def testToolsMCPPagination(self):
        """
        Test loading tools across multiple paginated list_tools responses
        """

        first = MCPToolSchema(name="first", description="First tool", inputSchema={"type": "object", "properties": {}})
        second = MCPToolSchema(name="second", description="Second tool", inputSchema={"type": "object", "properties": {}})
        third = MCPToolSchema(name="third", description="Third tool", inputSchema={"type": "object", "properties": {}})

        # Supported mcp versions take params=PaginatedRequestParams(cursor=...)
        class SessionV2:
            """
            Mock MCP 2.x session returning paginated tool lists.
            """

            def __init__(self):
                self.cursors = []

            async def list_tools(self, *, params=None):
                """
                Return paginated tools using MCP 2.x params style.
                """

                cursor = params.cursor if params else None
                self.cursors.append(cursor)
                if cursor is None:
                    return ListToolsResult(tools=[first], nextCursor="page2")
                if cursor == "page2":
                    return ListToolsResult(tools=[second], nextCursor="page3")
                return ListToolsResult(tools=[third], nextCursor=None)

        session = SessionV2()
        with patch.object(MCPTool, "run", side_effect=lambda url, transport, action, headers=None: asyncio.run(action(session))):
            tools = MCPTool.load("http://127.0.0.1/mcp")

        self.assertEqual([tool.name for tool in tools], ["first", "second", "third"])
        self.assertEqual(session.cursors, [None, "page2", "page3"])

    def testToolsMCPResources(self):
        """
        Test MCP tools return resources, links and descriptions of binary data along with text
        """

        server = mcpserver()
        status = TextContent(type="text", text="downloaded file")

        # pylint: disable=W0612
        @server.tool(description="Reads a file")
        def read() -> CallToolResult:
            resource = TextResourceContents(uri="repo://txtai/README.md", mimeType="text/plain", text="# txtai")
            return CallToolResult(content=[status, EmbeddedResource(type="resource", resource=resource)])

        @server.tool(description="Reads an empty file")
        def empty() -> CallToolResult:
            resource = TextResourceContents(uri="repo://txtai/empty.txt", text="")
            return CallToolResult(content=[status, EmbeddedResource(type="resource", resource=resource)])

        @server.tool(description="Links to a file")
        def link() -> CallToolResult:
            return CallToolResult(content=[status, ResourceLink(type="resource_link", name="README.md", uri="repo://txtai/README.md")])

        @server.tool(description="Returns binary data")
        def binary() -> CallToolResult:
            return CallToolResult(
                content=[
                    ImageContent(type="image", data="AAAA", mimeType="image/png"),
                    AudioContent(type="audio", data="AAAA", mimeType="audio/wav"),
                    EmbeddedResource(type="resource", resource=BlobResourceContents(uri="repo://txtai/logo", blob="AAAA", mimeType="image/png")),
                    EmbeddedResource(type="resource", resource=BlobResourceContents(uri="repo://txtai/data", blob="AAAA")),
                ]
            )

        @server.tool(description="Fails with a resource")
        def fail() -> CallToolResult:
            resource = TextResourceContents(uri="repo://txtai/error.log", text="out of memory")
            return CallToolResult(content=[EmbeddedResource(type="resource", resource=resource)], isError=True)

        for app, path, transport in [(server.streamable_http_app(), "/mcp", "streamable-http"), (server.sse_app(), "/sse", "sse")]:
            with self.subTest(transport=transport), Server(app) as port:
                tools = {tool.name: tool for tool in ToolFactory.create({"tools": [f"http://127.0.0.1:{port}{path}"]})}

                # Text of an embedded resource, such as a file
                self.assertEqual(tools["read"](), "downloaded file\n# txtai")
                self.assertEqual(tools["empty"](), "downloaded file\n")

                # Links have the name and address of the resource
                self.assertEqual(tools["link"](), "downloaded file\n[README.md](repo://txtai/README.md)")

                # Binary data is described
                self.assertEqual(
                    tools["binary"]().split("\n"),
                    ["[image: image/png]", "[audio: audio/wav]", "[resource: repo://txtai/logo image/png]", "[resource: repo://txtai/data]"],
                )

                # Errors have the same text
                with self.assertRaisesRegex(RuntimeError, "out of memory"):
                    tools["fail"]()

    def testToolsMCPStructured(self):
        """
        Test MCP tools return structured results and declare their output type
        """

        server = mcpserver()

        class Point(BaseModel):
            """
            Point
            """

            x: int
            y: int

        # pylint: disable=W0612
        @server.tool(description="Searches")
        def search(query: str) -> list[dict]:
            return [{"id": "0", "text": query, "score": 0.9}, {"id": "1", "text": "cat", "score": 0.1}]

        @server.tool(description="Gets a point")
        def point() -> Point:
            return Point(x=1, y=2)

        @server.tool(description="Counts")
        def count() -> Optional[int]:
            return 2

        @server.tool(description="Untyped")
        def untyped():
            return "text"

        for app, path, transport in [(server.streamable_http_app(), "/mcp", "streamable-http"), (server.sse_app(), "/sse", "sse")]:
            with self.subTest(transport=transport), Server(app) as port:
                tools = {tool.name: tool for tool in ToolFactory.create({"tools": [f"http://127.0.0.1:{port}{path}"]})}

                # Lists stay lists instead of one text block per item
                self.assertEqual(tools["search"].output, "array")
                results = [{"id": "0", "text": "quartz", "score": 0.9}, {"id": "1", "text": "cat", "score": 0.1}]
                self.assertEqual(tools["search"]({"query": "quartz"}), results)

                # Objects are returned as is
                self.assertEqual(tools["point"].output, "object")
                self.assertEqual(tools["point"](), {"x": 1, "y": 2})

                # Outputs without a single type
                self.assertEqual(tools["count"].output, "any")
                self.assertEqual(tools["count"](), 2)

                # Tools without an output schema return text
                self.assertEqual(tools["untyped"].output, "any")
                self.assertEqual(tools["untyped"](), "text")

        # FastMCP marks wrapped results
        schema = {"type": "object", "properties": {"result": {"type": "array"}}, "x-fastmcp-wrap-result": True}
        self.assertTrue(MCPTool.wrapped(schema))
        self.assertEqual(MCPTool.outputtype(schema, True), "array")
        self.assertFalse(MCPTool.wrapped({"type": "object", "properties": {"result": {"type": "string"}, "other": {}}}))


def mcpserver():
    """
    Creates a MCP server for tests. MCPServer configures root logging at its log level, which defaults to INFO.
    This server keeps the WARNING default, so the MCP SDK and HTTP client don't log every session and request.

    Returns:
        MCPServer
    """

    return MCPServer("test", log_level="WARNING")


class Server:
    """
    Runs an ASGI application on a local port for the duration of a with block.
    """

    def __init__(self, app):
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        self.thread = Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        while not self.server.started:
            time.sleep(0.05)

        return self.server.servers[0].sockets[0].getsockname()[1]

    def __exit__(self, *args):
        self.server.should_exit = True
        self.thread.join()
