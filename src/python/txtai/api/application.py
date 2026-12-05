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
    Initializes the API instance and adds routes to application.

    Args:
        application: FastAPI application to initialize

    Returns:
        MCP ASGI application if MCP is enabled, None otherwise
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

    # Add Model Context Protocol (MCP) service, if applicable
    return createmcp(application, config)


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


def createmcp(application, config):
    """
    Create a MCP service if necessary.

    Args:
        application: FastAPI Application
        config: configuration

    Returns:
        MCP ASGI application if MCP is enabled, None otherwise
    """

    mcp = config.get("mcp")
    if mcp:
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

        # Create MCP server with a tool for each API endpoint
        server = FastMCP.from_fastapi(application, httpx_client_kwargs=clientargs, **mcpargs)

        # Serve MCP over streamable HTTP at /mcp
        mcp = server.http_app(path="/mcp")
        application.mount("/", mcp)

        return mcp

    return None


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


# FastAPI instance txtai API instances
app, INSTANCE = create(), None
