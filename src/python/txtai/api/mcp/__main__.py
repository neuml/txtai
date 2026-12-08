"""
Runs the MCP service over stdio
"""

from fastapi import FastAPI

from .. import application
from .stdio import stdio

if __name__ == "__main__":
    stdio()
