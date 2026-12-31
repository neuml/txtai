"""
OpenCode module tests
"""

import json
import unittest

from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Thread

from txtai.pipeline import LLM


class RequestHandler(BaseHTTPRequestHandler):
    """
    Test HTTP handler. Stores messages by session, same as an OpenCode server.
    """

    # Session messages
    sessions = {}

    def do_POST(self):
        """
        POST request handler.
        """

        request = self.rfile.read(int(self.headers.get("content-length", 0)))
        if self.path == "/session":
            # Create a new session
            uid = str(len(self.sessions))
            self.sessions[uid] = []
        else:
            # Add message to existing session
            uid = self.path.split("/")[2]
            self.sessions[uid].append(json.loads(request)["parts"][0]["text"])

        # Mock response
        content = "application/json"
        response = json.dumps({"id": uid, "parts": [{"type": "text", "text": "blue"}]})

        # Encode response as bytes
        response = response.encode("utf-8")

        self.send_response(200)
        self.send_header("content-type", content)
        self.send_header("content-length", len(response))
        self.end_headers()

        self.wfile.write(response)
        self.wfile.flush()


class TestOpenCode(unittest.TestCase):
    """
    OpenCode tests.
    """

    @classmethod
    def setUpClass(cls):
        """
        Create mock http server.
        """

        cls.httpd = HTTPServer(("127.0.0.1", 8005), RequestHandler)

        server = Thread(target=cls.httpd.serve_forever, daemon=True)
        server.start()

    @classmethod
    def tearDownClass(cls):
        """
        Shutdown mock http server.
        """

        cls.httpd.shutdown()

    def testGeneration(self):
        """
        Test generation with OpenCode
        """

        # Test model generation with LiteLLM
        model = LLM("opencode/big-pickle", url="http://127.0.0.1:8005")
        self.assertEqual(model("The sky is"), "blue")

    def testSessionCall(self):
        """
        Test that each call has a separate session by default
        """

        RequestHandler.sessions.clear()

        model = LLM("opencode/big-pickle", url="http://127.0.0.1:8005")
        self.assertEqual(model(["Prompt 1", "Prompt 2"]), ["blue", "blue"])
        self.assertEqual(list(model("Prompt 3", stream=True)), ["blue"])

        self.assertEqual(list(RequestHandler.sessions.values()), [["Prompt 1", "Prompt 2"], ["Prompt 3"]])

    def testSessionShared(self):
        """
        Test keeping a single session for all calls
        """

        RequestHandler.sessions.clear()

        model = LLM("opencode/big-pickle", url="http://127.0.0.1:8005", session=True)
        self.assertEqual(model("Prompt 1"), "blue")
        self.assertEqual(model("Prompt 2"), "blue")

        self.assertEqual(list(RequestHandler.sessions.values()), [["Prompt 1", "Prompt 2"]])
