"""
Optional API component tests
"""

import importlib
import subprocess
import sys
import unittest

from unittest.mock import patch

from fastapi.testclient import TestClient

from txtai.api import application, cluster


class TestOptionalAPI(unittest.TestCase):
    """
    Test that the web API works without clustering or MCP dependencies.
    """

    def testCluster(self):
        """
        Test the server without aiohttp and report the extra required for clustering.
        """

        try:
            with patch.dict(sys.modules, {"aiohttp": None}):
                importlib.reload(cluster)
                with patch.object(application.Application, "read", return_value={}):
                    with TestClient(application.create()) as client:
                        self.assertEqual(client.get("/openapi.json").status_code, 200)
                        self.assertIsNone(application.get().cluster)

                with self.assertRaisesRegex(ImportError, "api-cluster"):
                    application.API({"cluster": {"shards": []}})
        finally:
            importlib.reload(cluster)

    def testMCP(self):
        """
        Test the server without FastMCP and report the extra required when MCP is enabled.
        """

        try:
            with patch.dict(sys.modules, {"fastmcp": None, "fastmcp.server.dependencies": None}):
                importlib.reload(application)
                with patch.object(application.Application, "read", return_value={}):
                    with TestClient(application.create()) as client:
                        self.assertEqual(client.get("/openapi.json").status_code, 200)

                self.assertIsNone(application.createmcp(application.create(), {"mcp": False}))
                with self.assertRaisesRegex(ImportError, "api-mcp"):
                    application.createmcp(application.create(), {"mcp": True})
        finally:
            importlib.reload(application)

    def testServer(self):
        """
        Test clustering without the server or MCP dependencies in a fresh interpreter.
        """

        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.modules.update(fastapi=None, fastmcp=None); "
                "from txtai.api import API, Cluster; "
                "assert API({}).cluster is None; assert Cluster({'shards': []}).count() == 0",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
