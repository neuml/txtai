"""
Runs the MCP service over stdio
"""

from fastapi import FastAPI

from .. import application


def main():
    """
    Serves the MCP tools of an API configuration over stdio, for MCP clients that start local servers as a subprocess.
    The configuration is read from the CONFIG environment variable, the same as the API.

    Tools call the API in-process, so no HTTP server, port or token is needed. The client that starts this process
    controls access to it.
    """

    # Create the API without application dependencies such as TOKEN, which require HTTP request headers
    app = FastAPI()
    config = application.configure(app)

    # Use the MCP options of the configuration, if any
    mcp = config.get("mcp")
    application.mcpserver(app, mcp if isinstance(mcp, dict) else True).run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()
