"""
MCP imports
"""

import asyncio

from concurrent.futures import ThreadPoolExecutor

# Conditional import
try:
    from mcp import ClientSession
    from mcp.client.sse import sse_client
    from mcp.client.streamable_http import streamable_http_client

    MCP = True
except ImportError:
    MCP = False

from .base import Tool


class MCPTool(Tool):
    """
    The MCPTool runs a tool on a Model Context Protocol (MCP) server with the official MCP Python SDK.
    """

    # pylint: disable=W0231
    def __init__(self, url, tool, transport):
        """
        Creates a MCPTool.

        Args:
            url: MCP server url
            tool: MCP tool definition, as listed by the server
            transport: MCP transport, "streamable-http" or "sse"
        """

        self.url = url
        self.transport = transport

        # Read by the protocol's field names, which are the same in every version of the MCP SDK
        tool = tool.model_dump(by_alias=True)

        # Tool parameters
        self.name = tool["name"]
        self.description = tool["description"] if tool.get("description") else tool["name"]
        self.inputs = MCPTool.parameters(tool["inputSchema"])
        self.output = "any"

        # Validate parameters and initialize tool
        super().__init__()

    # pylint: disable=W0221
    def forward(self, **kwargs):
        """
        Runs the tool on the MCP server.

        Args:
            kwargs: tool arguments

        Returns:
            text content of the tool result
        """

        result = MCPTool.run(self.url, self.transport, lambda session: session.call_tool(self.name, kwargs)).model_dump(by_alias=True)
        text = "\n".join(content["text"] for content in result["content"] if content["type"] == "text")

        if result["isError"]:
            raise RuntimeError(text)

        return text

    @staticmethod
    def load(url):
        """
        Loads the tools of a MCP server.

        Args:
            url: MCP server url

        Returns:
            list of MCPTool
        """

        if not MCP:
            raise ImportError('MCPTool is not available - install "agent" extra to enable')

        # Streamable HTTP is the current transport. Servers that don't accept it are tried with the
        # HTTP+SSE transport it replaced, as the MCP specification recommends for backwards compatibility.
        try:
            transport, tools = "streamable-http", MCPTool.run(url, "streamable-http", lambda session: session.list_tools())
        except Exception:  # pylint: disable=W0718
            transport, tools = "sse", MCPTool.run(url, "sse", lambda session: session.list_tools())

        return [MCPTool(url, tool, transport) for tool in tools.tools]

    @staticmethod
    def parameters(schema):
        """
        Converts a MCP tool input schema to tool inputs. Each input keeps its JSON schema, such as allowed values
        and array item types, so agents see the same arguments as the server validates.

        Args:
            schema: MCP tool input JSON schema

        Returns:
            tool inputs dictionary
        """

        required = schema.get("required", [])

        inputs = {}
        for name, parameter in schema.get("properties", {}).items():
            # Inputs without a single type (i.e. anyOf) accept any value and optional inputs are nullable
            inputs[name] = {"type": "any", "description": "see tool description", **parameter}
            if name not in required:
                inputs[name]["nullable"] = True

        return inputs

    @staticmethod
    def run(url, transport, action):
        """
        Connects to a MCP server and runs an action with the client session.

        Args:
            url: MCP server url
            transport: MCP transport, "streamable-http" or "sse"
            action: function that takes a client session and returns an awaitable

        Returns:
            action result
        """

        async def connect():
            client = streamable_http_client(url) if transport == "streamable-http" else sse_client(url)
            async with client as streams, ClientSession(streams[0], streams[1]) as session:
                await session.initialize()
                return await action(session)

        # Run in a separate thread, so this also works when the calling thread already has a running event loop
        with ThreadPoolExecutor(1) as executor:
            return executor.submit(asyncio.run, connect()).result()
