"""
LiteLLM module tests
"""

import json
import os
import time
import unittest
import uuid

from unittest.mock import patch

from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Thread

from txtai.pipeline import LLM


class RequestHandler(BaseHTTPRequestHandler):
    """
    Test HTTP handler.
    """

    def do_POST(self):
        """
        POST request handler.
        """

        # Parse input headers
        length = int(self.headers["content-length"])
        data = json.loads(self.rfile.read(length))

        if data.get("stream"):
            # Mock streaming response
            content = "application/octet-stream"
            chunk = {
                "id": str(uuid.uuid4()),
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": "test",
                "choices": [{"index": 0, "delta": {"content": "blue"}, "finish_reason": "stop"}],
            }

            response = f"data: {json.dumps(chunk)}\n\n"

            # Trailing usage chunk without choices, sent when requested with stream_options
            if data.get("stream_options", {}).get("include_usage"):
                usage = {**chunk, "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
                response += f"data: {json.dumps(usage)}\n\n"

            response += "data: [DONE]\n\n"
        else:
            # Mock standard response
            content = "application/json"
            response = json.dumps(
                {
                    "id": str(uuid.uuid4()),
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": "test",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "blue"}, "finish_reason": "stop"}],
                }
            )

        # Encode response as bytes
        response = response.encode("utf-8")

        self.send_response(200)
        self.send_header("content-type", content)
        self.send_header("content-length", len(response))
        self.end_headers()

        self.wfile.write(response)
        self.wfile.flush()


class TestLiteLLM(unittest.TestCase):
    """
    LiteLLM tests.
    """

    @classmethod
    def setUpClass(cls):
        """
        Create mock http server.
        """

        cls.httpd = HTTPServer(("127.0.0.1", 8000), RequestHandler)

        server = Thread(target=cls.httpd.serve_forever, daemon=True)
        server.start()

    @classmethod
    def tearDownClass(cls):
        """
        Shutdown mock http server.
        """

        cls.httpd.shutdown()

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test"})
    def testGeneration(self):
        """
        Test generation with LiteLLM
        """

        # Test model generation with LiteLLM
        model = LLM("openai/gpt-4o", api_base="http://127.0.0.1:8000")
        self.assertEqual(model("The sky is"), "blue")

        # Test default role
        self.assertEqual(model("The sky is", defaultrole="user"), "blue")

        # Test streaming
        self.assertEqual(" ".join(x for x in model("The sky is", stream=True)), "blue")

        # Test streaming with a trailing usage chunk that has no choices
        self.assertEqual(" ".join(x for x in model("The sky is", stream=True, stream_options={"include_usage": True})), "blue")

        # Test vision
        self.assertEqual(model.isvision(), False)

    @patch("txtai.pipeline.llm.litellm.api.completion")
    def testNoChoices(self, completion):
        """
        Test streaming and standard responses that have no choices key
        """

        model = LLM("openai/gpt-4o")

        completion.return_value = [{"choices": [{"delta": {"content": "blue"}}]}, {"usage": {"total_tokens": 5}}]
        self.assertEqual(" ".join(model("The sky is", stream=True)), "blue")

        completion.return_value = {"usage": {"total_tokens": 5}}
        self.assertEqual(model("The sky is"), "")
