"""
FastAPI application module
"""

import asyncio
import inspect
import os
import sys

from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI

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
    mcp_ctx = createmcp(application, config)

    if mcp_ctx:
        async with mcp_ctx:
            yield
    else:
        yield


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
        async context manager for MCP lifespan, or None
    """

    mcp = config.get("mcp")
    if mcp:
        # pylint: disable=C0415
        from fastmcp import FastMCP  # lazy import: only load when MCP is configured

        # MCP service arguments
        mcpargs = mcp.get("mcpargs", {}) if isinstance(mcp, dict) else {}

        # Create FastMCP server from FastAPI application routes
        server = FastMCP.from_fastapi(application, **mcpargs)

        # Build ASGI app and mount at /mcp
        mcp_http = server.http_app(path="/mcp")
        application.mount("/mcp", mcp_http)

        return mcp_http.lifespan(mcp_http)

    return None


def start():
    """
    Runs application lifespan handler.
    """

    asyncio.run(_start(app))


async def _start(application):
    """
    Async helper used by start() to run the lifespan setup phase.
    """

    async with lifespan(application):
        pass


# FastAPI instance txtai API instances
app, INSTANCE = create(), None
