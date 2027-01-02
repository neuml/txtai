"""
MCP imports
"""

import asyncio
import os

from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack

# Conditional import
try:
    from mcp import ClientSession
    from mcp.client.sse import sse_client
    from mcp.client.streamable_http import streamable_http_client
    from mcp.shared._httpx_utils import create_mcp_http_client
    from mcp.types import PaginatedRequestParams

    MCP = True
except ImportError:
    MCP = False

from .base import Tool


class MCPTool(Tool):
    """
    The MCPTool runs a tool on a Model Context Protocol (MCP) server with the official MCP Python SDK.
    """

    # pylint: disable=W0231
    def __init__(self, url, tool, transport, headers=None):
        """
        Creates a MCPTool.

        Args:
            url: MCP server url
            tool: MCP tool definition, as listed by the server
            transport: MCP transport, "streamable-http" or "sse"
            headers: optional HTTP headers sent with each request, such as Authorization
        """

        self.url = url
        self.transport = transport
        self.headers = headers

        # Read by the protocol's field names, which are the same in every version of the MCP SDK
        tool = tool.model_dump(by_alias=True)

        # Tool parameters
        self.name = tool["name"]
        self.description = tool["description"] if tool.get("description") else tool["name"]
        self.inputs = MCPTool.parameters(tool["inputSchema"])

        # Output type and whether structured results wrap the value in a "result" field
        self.wrapresult = MCPTool.wrapped(tool.get("outputSchema"))
        self.output = MCPTool.outputtype(tool.get("outputSchema"), self.wrapresult)

        # Validate parameters and initialize tool
        super().__init__()

    # pylint: disable=W0221
    def forward(self, **kwargs):
        """
        Runs the tool on the MCP server.

        Args:
            kwargs: tool arguments

        Returns:
            structured content of the tool result when the server sends it, otherwise its content as text
        """

        result = MCPTool.run(self.url, self.transport, lambda session: session.call_tool(self.name, kwargs), self.headers).model_dump(by_alias=True)
        text = "\n".join(MCPTool.text(content) for content in result["content"])

        if result["isError"]:
            raise RuntimeError(text)

        # Structured content keeps the tool's return value, such as a list, which the text content splits into
        # one block per item
        structured = result.get("structuredContent")
        if structured is not None:
            return structured["result"] if self.wrapresult and isinstance(structured, dict) and "result" in structured else structured

        return text

    @staticmethod
    def load(url, headers=None):
        """
        Loads the tools of a MCP server.

        Args:
            url: MCP server url
            headers: optional HTTP headers sent with each request, such as Authorization

        Returns:
            list of MCPTool
        """

        if not MCP:
            raise ImportError('MCPTool is not available - install "agent" extra to enable')

        # Streamable HTTP is the current transport. Servers that don't accept it are tried with the
        # HTTP+SSE transport it replaced, as the MCP specification recommends for backwards compatibility.
        try:
            transport, tools = "streamable-http", MCPTool.run(url, "streamable-http", MCPTool.listtools, headers)
        except Exception:  # pylint: disable=W0718
            transport, tools = "sse", MCPTool.run(url, "sse", MCPTool.listtools, headers)

        return [MCPTool(url, tool, transport, headers) for tool in tools]

    @staticmethod
    async def listtools(session):
        """
        Lists all tools from a MCP client session, following pagination cursors when present.

        Args:
            session: initialized MCP ClientSession

        Returns:
            list of MCP tool definitions
        """

        tools, cursor, seen = [], None, set()

        while True:
            page = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
            tools.extend(page.tools)

            cursor = getattr(page, "nextCursor", None) or getattr(page, "next_cursor", None)
            if not cursor or cursor in seen:
                break

            seen.add(cursor)

        return tools

    @staticmethod
    def authorization(config):
        """
        Gets the HTTP headers for a MCP server configuration. A `token` is sent as a bearer token in the Authorization header.
        When no token is configured, the MCP_TOKEN environment variable is used, so the token doesn't need to be stored in the
        configuration. Explicit headers take precedence.

        Args:
            config: MCP server configuration with a `url` and optional `headers` and `token`

        Returns:
            HTTP headers or None if there aren't any
        """

        headers = dict(config.get("headers") or {})
        token = config.get("token", os.environ.get("MCP_TOKEN"))

        if token and not any(name.lower() == "authorization" for name in headers):
            headers["Authorization"] = f"Bearer {token}"

        return headers if headers else None

    @staticmethod
    def text(content):
        """
        Converts a content block of a MCP tool result to text. Servers can return files as embedded resources or as links
        to resources. Binary data can't be returned as text, so it's replaced with a short description.

        Args:
            content: MCP content block

        Returns:
            text
        """

        if content["type"] == "text":
            return content["text"]

        if content["type"] == "resource_link":
            return f"[{content['name']}]({content['uri']})"

        # Embedded resources have either text or binary data
        resource = content.get("resource", {})
        if resource.get("text") is not None:
            return resource["text"]

        # Images, audio and binary resources
        details = [resource.get("uri"), content.get("mimeType") or resource.get("mimeType")]
        return f"[{content['type']}: {' '.join(str(detail) for detail in details if detail)}]"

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
    def wrapped(schema):
        """
        Checks if a MCP tool output schema wraps the return value in a "result" field. MCP servers such as FastMCP and
        the MCP Python SDK do this for return values that aren't objects, since structured content must be an object.

        Args:
            schema: MCP tool output JSON schema or None

        Returns:
            True if structured results wrap the return value, False otherwise
        """

        if not schema:
            return False

        # FastMCP marks wrapped outputs, the MCP Python SDK uses an object with a single required "result" field
        marked = bool(schema.get("x-fastmcp-wrap-result"))
        return marked or (list(schema.get("properties", {})) == ["result"] and schema.get("required") == ["result"])

    @staticmethod
    def outputtype(schema, wrapped):
        """
        Gets the tool output type from a MCP tool output schema.

        Args:
            schema: MCP tool output JSON schema or None
            wrapped: True if structured results wrap the return value in a "result" field

        Returns:
            output type, "any" when the schema doesn't have a single type
        """

        if schema and wrapped:
            schema = schema.get("properties", {}).get("result", {})

        types = ["string", "boolean", "integer", "number", "array", "object", "null"]
        return schema["type"] if schema and schema.get("type") in types else "any"

    @staticmethod
    def run(url, transport, action, headers=None):
        """
        Connects to a MCP server and runs an action with the client session.

        Args:
            url: MCP server url
            transport: MCP transport, "streamable-http" or "sse"
            action: function that takes a client session and returns an awaitable
            headers: optional HTTP headers sent with each request

        Returns:
            action result
        """

        async def connect():
            async with AsyncExitStack() as stack:
                if transport == "streamable-http":
                    # The streamable HTTP client takes headers through its HTTP client. The MCP SDK creates it, since
                    # the HTTP library it uses differs between SDK versions.
                    client = await stack.enter_async_context(create_mcp_http_client(headers=headers))
                    streams = await stack.enter_async_context(streamable_http_client(url, http_client=client))
                else:
                    streams = await stack.enter_async_context(sse_client(url, headers=headers))

                session = await stack.enter_async_context(ClientSession(streams[0], streams[1]))
                await session.initialize()
                return await action(session)

        # Run in a separate thread, so this also works when the calling thread already has a running event loop
        with ThreadPoolExecutor(1) as executor:
            return executor.submit(asyncio.run, connect()).result()
