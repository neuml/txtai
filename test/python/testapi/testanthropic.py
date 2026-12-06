"""
Anthropic API module tests
"""

import json
import os
import tempfile
import unittest

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from txtai.api import application

# pylint: disable=C0411
from utils import Utils

# API Configuration
CONFIG = """
# Enable Anthropic-compatible API
anthropic: True

# Allow indexing of documents
writable: True

# Agent configuration
agent:
    hello:
        max_iterations: 1

# Embeddings settings
embeddings:
    path: sentence-transformers/nli-mpnet-base-v2
    content: True

# LLM configuration
llm:
    path: hf-internal-testing/tiny-random-LlamaForCausalLM

# Text segmentation
segmentation:

# Workflow
workflow:
    echo:
        tasks:
            - task: console
"""


class TestAnthropic(unittest.TestCase):
    """
    Tests for Anthropic-compatible API endpoint for txtai.
    """

    @staticmethod
    @patch.dict(os.environ, {"CONFIG": os.path.join(tempfile.gettempdir(), "testanthropic.yml"), "API_CLASS": "txtai.api.API"})
    def start():
        """
        Starts a mock FastAPI client.
        """

        config = os.path.join(tempfile.gettempdir(), "testanthropic.yml")

        with open(config, "w", encoding="utf-8") as output:
            output.write(CONFIG)

        # Create new application and set on client
        application.app = application.create()
        client = TestClient(application.app)
        application.start()

        # Patch LLM to generate answer
        agent = application.get().agents["hello"]
        agent.process.model.llm = lambda *args, **kwargs: 'Action:\n{"name": "final_answer", "arguments": "Hi"}'

        return client

    @classmethod
    def setUpClass(cls):
        """
        Create API client on creation of class.
        """

        cls.client = TestAnthropic.start()

        cls.data = [
            "US tops 5 million confirmed virus cases",
            "Canada's last fully intact ice shelf has suddenly collapsed, forming a Manhattan-sized iceberg",
            "Beijing mobilises invasion craft along coast as Taiwan tensions escalate",
            "The National Park Service warns against sacrificing slower friends in a bear attack",
            "Maine man wins $1M from $25 lottery ticket",
            "Make huge profits without work, earn up to $100,000 a day",
        ]

        # Index data
        cls.client.post("add", json=[{"id": x, "text": row} for x, row in enumerate(cls.data)])
        cls.client.get("index")

    def testMessagesAgent(self):
        """
        Test a messages request with an agent
        """

        response = self.client.post(
            "/v1/messages", json={"messages": [{"role": "user", "content": "Hello"}], "model": "hello", "max_tokens": 100}
        ).json()

        self.assertEqual(response["content"][0]["text"], "Hi")

    def testMessagesContentBlocks(self):
        """
        Test a messages request with content blocks
        """

        response = self.client.post(
            "/v1/messages",
            json={
                "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
                "model": "segmentation",
                "max_tokens": 100,
            },
        ).json()

        self.assertEqual(response["content"][0]["text"], "Hello")

    def testMessagesEmpty(self):
        """
        Test a messages request with no messages returns an Anthropic-format error
        """

        response = self.client.post("/v1/messages", json={"messages": [], "model": "llm", "max_tokens": 100})

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["type"], "error")
        self.assertEqual(response.json()["error"]["type"], "invalid_request_error")

    def testMessagesLLM(self):
        """
        Test a messages request with a LLM
        """

        response = self.client.post(
            "/v1/messages", json={"messages": [{"role": "user", "content": "Hello"}], "model": "llm", "max_tokens": 100}
        ).json()

        self.assertIsNotNone(response["content"][0]["text"])

    def testMessagesMaxTokens(self):
        """
        Test a messages request passes max_tokens as maxlength to the LLM
        """

        messages = [{"role": "user", "content": "Hello"}]

        llm = MagicMock(return_value="Hi")
        with patch.dict(application.get().pipelines, {"llm": llm}):
            self.client.post("/v1/messages", json={"messages": messages, "model": "llm", "max_tokens": 50})
            self.assertEqual(llm.call_args.kwargs["maxlength"], 50)

    def testMessagesPipeline(self):
        """
        Test a messages request with a pipeline
        """

        response = self.client.post(
            "/v1/messages", json={"messages": [{"role": "user", "content": "Hello"}], "model": "segmentation", "max_tokens": 100}
        ).json()

        self.assertEqual(response["content"][0]["text"], "Hello")

    def testMessagesResponseFormat(self):
        """
        Test that a messages request follows the Anthropic response format
        """

        response = self.client.post(
            "/v1/messages", json={"messages": [{"role": "user", "content": "Hello"}], "model": "segmentation", "max_tokens": 100}
        ).json()

        self.assertTrue(response["id"].startswith("msg_"))
        self.assertEqual(response["type"], "message")
        self.assertEqual(response["role"], "assistant")
        self.assertEqual(response["content"][0]["type"], "text")
        self.assertEqual(response["model"], "segmentation")
        self.assertEqual(response["stop_reason"], "end_turn")
        self.assertIsNone(response["stop_sequence"])
        self.assertIn("input_tokens", response["usage"])
        self.assertIn("output_tokens", response["usage"])

    def testMessagesSearch(self):
        """
        Test a messages request with an embeddings search
        """

        response = self.client.post(
            "/v1/messages",
            json={"messages": [{"role": "user", "content": "feel good story"}], "model": "embeddings", "max_tokens": 100},
        ).json()

        self.assertEqual(response["content"][0]["text"], self.data[4])

    def testMessagesStream(self):
        """
        Test a streaming messages request with an embeddings search
        """

        messages = [{"role": "user", "content": "feel good story"}]
        response = self.client.post(
            "/v1/messages", json={"messages": messages, "model": "embeddings", "max_tokens": 100, "stream": True}
        )

        events = self.events(response.text)
        self.assertEqual(
            [event for event, _ in events],
            ["message_start", "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"],
        )
        self.assertEqual(events[2][1]["delta"]["text"], self.data[4])
        self.assertEqual(events[4][1]["delta"]["stop_reason"], "end_turn")

    def testMessagesStreamFormat(self):
        """
        Test that a streaming messages request follows the Anthropic event format
        """

        response = self.client.post(
            "/v1/messages",
            json={"messages": [{"role": "user", "content": "Hello"}], "model": "llm", "max_tokens": 100, "stream": True},
        )

        events = self.events(response.text)
        self.assertEqual(events[-1][0], "message_stop")

        # All events share one message id
        ids = {data["message"]["id"] for event, data in events if event == "message_start"}
        self.assertEqual(len(ids), 1)

        # Input tokens are reported on message start, output tokens on message delta
        self.assertIn("input_tokens", events[0][1]["message"]["usage"])
        self.assertIn("output_tokens", [data for event, data in events if event == "message_delta"][0]["usage"])

    def testMessagesSystem(self):
        """
        Test a messages request passes the system prompt to the LLM
        """

        messages = [{"role": "user", "content": "Hello"}]

        llm = MagicMock(return_value="Hi")
        with patch.dict(application.get().pipelines, {"llm": llm}):
            self.client.post(
                "/v1/messages",
                json={"messages": messages, "model": "llm", "max_tokens": 50, "system": "You are a helpful assistant"},
            )
            self.assertEqual(
                llm.call_args.args[0],
                [{"role": "system", "content": "You are a helpful assistant"}, {"role": "user", "content": "Hello"}],
            )

    def testMessagesWorkflow(self):
        """
        Test a messages request with a workflow
        """

        response = self.client.post(
            "/v1/messages", json={"messages": [{"role": "user", "content": "Hello"}], "model": "echo", "max_tokens": 100}
        ).json()

        self.assertEqual(response["content"][0]["text"], "Hello")

    @staticmethod
    def events(text):
        """
        Parses server-sent events from a streaming response.

        Args:
            text: response text

        Returns:
            list of (event name, event data)
        """

        parsed = []
        for block in text.split("\n\n"):
            if not block:
                continue

            lines = dict(line.split(": ", 1) for line in block.split("\n"))
            parsed.append((lines["event"], json.loads(lines["data"])))

        return parsed
