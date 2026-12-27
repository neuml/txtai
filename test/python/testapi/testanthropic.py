"""
Anthropic API module tests
"""

import json
import os
import tempfile
import unittest

from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from txtai.api import application
from txtai.api.routers import anthropic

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

    def events(self, response):
        """
        Parses a streaming response into a list of (event type, event data).

        Args:
            response: streaming response

        Returns:
            [(event type, event data)]
        """

        events = []
        for event in response.text.split("\n\n"):
            if event:
                name, data = event.split("\n")
                events.append((name[len("event: ") :], json.loads(data[len("data: ") :])))

        return events

    def testMessagesAgent(self):
        """
        Test a messages request with an agent
        """

        response = self.client.post("/v1/messages", json={"messages": [{"role": "user", "content": "Hello"}], "model": "hello"}).json()

        self.assertEqual(response["content"][0]["text"], "Hi")

    def testMessagesContentBlocks(self):
        """
        Test a messages request with content blocks
        """

        messages = [{"role": "user", "content": [{"type": "text", "text": "Hello"}, {"type": "text", "text": "World"}]}]
        response = self.client.post("/v1/messages", json={"messages": messages, "model": "echo"}).json()

        self.assertEqual(response["content"][0]["text"], "Hello\nWorld")

    def testMessagesLatestMessage(self):
        """
        Test a messages request with multiple messages
        """

        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hi, how can I help?"},
            {"role": "user", "content": "Hello"},
        ]
        response = self.client.post("/v1/messages", json={"messages": messages, "model": "segmentation"}).json()

        self.assertEqual(response["content"][0]["text"], "Hello")

    def testMessagesLLM(self):
        """
        Test a messages request with a LLM
        """

        response = self.client.post("/v1/messages", json={"messages": [{"role": "user", "content": "Hello"}], "model": "llm"}).json()

        self.assertIsNotNone(response["content"][0]["text"])

    def testMessagesLLMArguments(self):
        """
        Test that the system prompt, content blocks and max_tokens are passed to the LLM
        """

        messages = [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]

        llm = MagicMock(return_value="Hi")
        with patch.dict(application.get().pipelines, {"llm": llm}):
            # String system prompt
            response = self.client.post(
                "/v1/messages", json={"messages": messages, "model": "llm", "max_tokens": 50, "system": "You are a helpful assistant"}
            ).json()

            self.assertEqual(response["content"][0]["text"], "Hi")
            self.assertEqual(
                llm.call_args.args[0], [{"role": "system", "content": "You are a helpful assistant"}, {"role": "user", "content": "Hello"}]
            )
            self.assertEqual(llm.call_args.kwargs["maxlength"], 50)

            # System prompt as content blocks
            system = [{"type": "text", "text": "You are a helpful assistant"}]
            self.client.post("/v1/messages", json={"messages": messages, "model": "llm", "system": system})
            self.assertEqual(llm.call_args.args[0][0], {"role": "system", "content": "You are a helpful assistant"})

            # No system prompt
            self.client.post("/v1/messages", json={"messages": messages, "model": "llm"})
            self.assertEqual(llm.call_args.args[0], [{"role": "user", "content": "Hello"}])
            self.assertNotIn("maxlength", llm.call_args.kwargs)

    def testMessagesPipeline(self):
        """
        Test a messages request with a pipeline
        """

        response = self.client.post("/v1/messages", json={"messages": [{"role": "user", "content": "Hello"}], "model": "segmentation"}).json()

        self.assertEqual(response["content"][0]["text"], "Hello")

    def testMessagesResponseFormat(self):
        """
        Test that a messages response follows the Anthropic response format
        """

        response = self.client.post("/v1/messages", json={"messages": [{"role": "user", "content": "Hello"}], "model": "segmentation"}).json()

        self.assertTrue(response["id"].startswith("msg_"))
        self.assertEqual(response["type"], "message")
        self.assertEqual(response["role"], "assistant")
        self.assertEqual(response["model"], "segmentation")
        self.assertEqual(response["content"], [{"type": "text", "text": "Hello"}])
        self.assertEqual(response["stop_reason"], "end_turn")
        self.assertIsNone(response["stop_sequence"])
        self.assertEqual(set(response["usage"]), {"input_tokens", "output_tokens"})

    def testMessagesSearch(self):
        """
        Test a messages request with an embeddings search
        """

        response = self.client.post("/v1/messages", json={"messages": [{"role": "user", "content": "feel good story"}], "model": "embeddings"}).json()

        self.assertEqual(response["content"][0]["text"], self.data[4])

    def testMessagesSearchStream(self):
        """
        Test a streaming messages request with an embeddings search and a max tokens setting
        """

        messages = [{"role": "user", "content": "feel good story"}]
        response = self.client.post("/v1/messages", json={"messages": messages, "model": "embeddings", "max_tokens": 50, "stream": True})

        deltas = [data["delta"] for name, data in self.events(response) if name == "content_block_delta"]
        self.assertEqual(deltas, [{"type": "text_delta", "text": self.data[4]}])

    def testMessagesStream(self):
        """
        Test that a streaming messages request with a LLM follows the Anthropic event format
        """

        response = self.client.post("/v1/messages", json={"messages": [{"role": "user", "content": "Hello"}], "model": "llm", "stream": True})

        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))

        events = self.events(response)
        names = [name for name, _ in events]

        # Event sequence
        self.assertEqual(names[:2], ["message_start", "content_block_start"])
        self.assertEqual(set(names[2:-3]), {"content_block_delta"})
        self.assertEqual(names[-3:], ["content_block_stop", "message_delta", "message_stop"])

        # Event type is also set in the data
        self.assertEqual([data["type"] for _, data in events], names)

        # Message start has an empty content list and the final message delta has the stop reason
        self.assertEqual(events[0][1]["message"]["content"], [])
        self.assertIsNone(events[0][1]["message"]["stop_reason"])
        self.assertEqual(events[-2][1]["delta"]["stop_reason"], "end_turn")

    def testMessagesWorkflow(self):
        """
        Test a messages request with a workflow
        """

        response = self.client.post("/v1/messages", json={"messages": [{"role": "user", "content": "Hello"}], "model": "echo"}).json()

        self.assertEqual(response["content"][0]["text"], "Hello")

    def testMessagesWorkflowStream(self):
        """
        Test a streaming messages request with a workflow and a max tokens setting
        """

        messages = [{"role": "user", "content": "Hello"}]
        response = self.client.post("/v1/messages", json={"messages": messages, "model": "echo", "max_tokens": 50, "stream": True})

        deltas = [data["delta"] for name, data in self.events(response) if name == "content_block_delta"]
        self.assertEqual(deltas, [{"type": "text_delta", "text": "Hello"}])


class TestAnthropicEmpty(unittest.TestCase):
    """
    Tests for Anthropic router empty search and workflow results.
    """

    @classmethod
    def setUpClass(cls):
        app = FastAPI()
        app.include_router(anthropic.router)
        cls.client = TestClient(app)

    def testMessagesSearchEmpty(self):
        """
        Test a messages request when an embeddings search returns no results
        """

        app = MagicMock(agents={}, pipelines={}, workflows={})
        app.search.return_value = []

        with patch.object(application, "get", return_value=app):
            response = self.client.post("/v1/messages", json={"messages": [{"role": "user", "content": "no match"}], "model": "embeddings"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["content"][0]["text"], "")

    def testMessagesWorkflowEmpty(self):
        """
        Test a messages request when a workflow yields no results
        """

        app = MagicMock(agents={}, pipelines={}, workflows={"echo": MagicMock()})
        app.workflow.return_value = iter([])

        with patch.object(application, "get", return_value=app):
            response = self.client.post("/v1/messages", json={"messages": [{"role": "user", "content": "Hello"}], "model": "echo"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["content"][0]["text"], "")
