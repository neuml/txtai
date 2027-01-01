"""
FastAPI application module
"""

import inspect
import os
import sys

from contextlib import asynccontextmanager, nullcontext

from fastapi import APIRouter, Depends, FastAPI

# Conditional import
try:
    from fastmcp import FastMCP
    from fastmcp.server.dependencies import get_http_headers
    from fastmcp.server.providers.openapi import MCPType
    from mcp.types import ToolAnnotations

    FASTMCP = True
except ImportError:
    FASTMCP = False

from .authorization import Authorization
from .base import API
from .extension import Extension
from .factory import APIFactory

from ..app import Application


def get():
    """
    Returns global API instance.

    Returns:
        API instance
    """

    return INSTANCE


def create():
    """
    Creates a FastAPI instance.
    """

    # Application dependencies
    dependencies = []

    # Default implementation of token authorization
    token = os.environ.get("TOKEN")
    if token:
        dependencies.append(Depends(Authorization(token)))

    # Add custom dependencies
    deps = os.environ.get("DEPENDENCIES")
    if deps:
        for dep in deps.split(","):
            # Create and add dependency
            dep = APIFactory.get(dep.strip())()
            dependencies.append(Depends(dep))

    # Create FastAPI application
    return FastAPI(lifespan=lifespan, dependencies=dependencies if dependencies else None)


def apirouters():
    """
    Lists available APIRouters.

    Returns:
        {router name: router}
    """

    # Get handle to api module
    api = sys.modules[".".join(__name__.split(".")[:-1])]

    available = {}
    for name, rclass in inspect.getmembers(api, inspect.ismodule):
        if hasattr(rclass, "router") and isinstance(rclass.router, APIRouter):
            available[name.lower()] = rclass.router

    return available


@asynccontextmanager
async def lifespan(application):
    """
    FastAPI lifespan event handler.

    Args:
        application: FastAPI application to initialize
    """

    # Initialize application
    mcp = initialize(application)

    # Run the MCP service lifespan, if applicable. It manages the MCP session state.
    async with mcp.lifespan(mcp) if mcp else nullcontext():
        yield


def initialize(application):
    """
    Initializes the API instance, adds routes to application and serves the Model Context Protocol (MCP) service
    over streamable HTTP at /mcp, if enabled.

    Args:
        application: FastAPI application to initialize

    Returns:
        MCP ASGI application if MCP is enabled, None otherwise
    """

    config = configure(application)

    # Add MCP server
    mcp = config.get("mcp")
    if mcp:
        return createmcp(application, mcp)

    # Standard API server
    return None


def configure(application):
    """
    Loads the configuration, creates the API instance and adds routes to application.

    Args:
        application: FastAPI application to configure

    Returns:
        configuration
    """

    # pylint: disable=W0603
    global INSTANCE

    # Load YAML settings
    config = Application.read(os.environ.get("CONFIG"))

    # Instantiate API instance
    api = os.environ.get("API_CLASS")
    INSTANCE = APIFactory.create(config, api) if api else API(config)

    # Get all known routers
    routers = apirouters()

    # Conditionally add routes based on configuration
    for name, router in routers.items():
        if name in config and enabled(config, name):
            application.include_router(router)

    # Special case for embeddings clusters
    if "cluster" in config and "embeddings" not in config and enabled(config, "embeddings"):
        application.include_router(routers["embeddings"])

    # Special case to add similarity instance for embeddings
    if "embeddings" in config and "similarity" not in config and enabled(config, "similarity"):
        application.include_router(routers["similarity"])

    # Execute extensions if present
    extensions = os.environ.get("EXTENSIONS")
    if extensions:
        for extension in extensions.split(","):
            # Create instance and execute extension
            extension = APIFactory.get(extension.strip(), Extension)()
            extension(application)

    return config


def enabled(config, name):
    """
    Check configuration to determine if a route is enabled or disabled

    Args:
        config: configuration
        name: route name

    Returns:
        True if a route is enabled, False otherwise
    """

    return config.get("routes", {}).get(name, True)


def createmcp(application, mcp):
    """
    Creates a MCP service and serves it over streamable HTTP at /mcp.

    Args:
        application: FastAPI Application
        mcp: MCP configuration, True or a dictionary of options

    Returns:
        MCP ASGI application
    """

    mcp = mcpserver(application, mcp).http_app(path="/mcp")
    application.mount("/", mcp)

    return mcp


def mcpserver(application, mcp):
    """
    Creates a MCP server with a tool for each API endpoint and a resource that describes the application.

    Args:
        application: FastAPI Application
        mcp: MCP configuration, True or a dictionary of options

    Returns:
        FastMCP server
    """

    if not FASTMCP:
        raise ImportError('MCP is not available - install "api-mcp" extra to enable')

    # HTTP Client arguments
    defaults = {"base_url": "http://apiserver", "timeout": 100}
    clientargs = mcp.get("clientargs", {}) if isinstance(mcp, dict) else {}
    clientargs = {**defaults, **clientargs}

    # Forward the caller's Authorization header, so API dependencies such as TOKEN authorize tool calls
    hooks = dict(clientargs.get("event_hooks", {}))
    hooks["request"] = [authorization, *hooks.get("request", [])]
    clientargs["event_hooks"] = hooks

    # MCP service arguments
    mcpargs = mcp.get("mcpargs", {}) if isinstance(mcp, dict) else {}
    tools = mcp.get("tools") if isinstance(mcp, dict) else None

    # Create MCP server with a tool for each API endpoint, or for each endpoint listed in tools
    server = FastMCP.from_fastapi(application, httpx_client_kwargs=clientargs, **{**mcpargs, **mcpoptions(application, tools, mcpargs)})

    # Read-only description of the application, so clients can see the index they're connected to and the names
    # of the pipelines, workflows and agents that the tools accept
    server.resource("txtai://application", name="application", mime_type="application/json")(describe)

    return server


def describe():
    """
    Describes the API instance, see Application.describe.

    Returns:
        application description
    """

    return INSTANCE.describe()


def mcpoptions(application, tools, mcpargs):
    """
    Builds the MCP service options that name, select and annotate the MCP tools.

    Args:
        application: FastAPI Application
        tools: list of tool names to expose, all tools if None
        mcpargs: MCP service arguments from the configuration

    Returns:
        FastMCP.from_fastapi options
    """

    # Name each tool after its route path. Configured names take precedence.
    paths = application.openapi()["paths"]
    names = {operation["operationId"]: toolname(path) for path, methods in paths.items() for operation in methods.values()}
    names = {**names, **mcpargs.get("mcp_names", {})}

    # Endpoints that change the index or stored files
    writes = {"add", "addimage", "addobject", "delete", "index", "reindex", "upload", "upsert"}

    # Endpoints that remove or replace indexed data
    destructive = {"delete", "index", "reindex"}

    # Endpoints whose effects depend on the tasks they're configured with
    openended = {"agent", "workflow", "v1_chat_completions", "v1_messages"}

    def routemap(route, mcptype):
        # Exclude endpoints not listed in tools
        return MCPType.EXCLUDE if tools is not None and toolname(route.path) not in tools else mcptype

    def annotate(route, component):
        name = toolname(route.path)

        # Agents and workflows run configured tasks, so their effects aren't known
        if name not in openended:
            write = name in writes
            component.annotations = ToolAnnotations(readOnlyHint=not write, destructiveHint=name in destructive if write else None)

    return {"mcp_names": names, "route_map_fn": routemap, "mcp_component_fn": annotate}


def toolname(path):
    """
    Gets a MCP tool name for a route path. For example, /search is search and /v1/chat/completions is v1_chat_completions.

    Args:
        path: route path

    Returns:
        tool name
    """

    return path.strip("/").replace("/", "_")


async def authorization(request):
    """
    Copies the Authorization header of the incoming MCP request to an API request made by a MCP tool.
    FastMCP forwards client headers to the API but excludes credential headers.

    Args:
        request: API request
    """

    headers = get_http_headers(include={"authorization"})
    if "authorization" in headers and "authorization" not in request.headers:
        request.headers["authorization"] = headers["authorization"]


def start():
    """
    Initializes the application without starting a server. Used for testing.
    """

    initialize(app)


# FastAPI application and txtai API instance
app, INSTANCE = create(), None
