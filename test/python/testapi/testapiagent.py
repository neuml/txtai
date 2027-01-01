"""
Agent API module tests
"""

import json
import os
import tempfile
import unittest

from unittest.mock import patch

from fastapi.testclient import TestClient

from txtai.api import API, application

# Configuration for agents
AGENTS = """
openai: True
anthropic: True

agent:
    test:
        max_iterations: 1
        tools:
            - name: testtool
              description: Test tool
              target: testapi.testapiagent.TestTool
    pydantic:
        backend: pydantic
        max_steps: 1

llm:
    path: hf-internal-testing/tiny-random-LlamaForCausalLM
"""


class TestAgent(unittest.TestCase):
    """
    API tests for agents.
    """

    @staticmethod
    @patch.dict(os.environ, {"CONFIG": os.path.join(tempfile.gettempdir(), "testapi.yml"), "API_CLASS": "txtai.api.API"})
    def start():
        """
        Starts a mock FastAPI client.
        """

        config = os.path.join(tempfile.gettempdir(), "testapi.yml")

        with open(config, "w", encoding="utf-8") as output:
            output.write(AGENTS)

        # Create new application and set on client
        application.app = application.create()
        client = TestClient(application.app)
        application.start()

        # Patch LLM to generate answer
        agents = application.get().agents
        agents["test"].process.model.llm = lambda *args, **kwargs: 'Action:\n{"name": "final_answer", "arguments": "Hi"}'
        agents["pydantic"].process.model.llm = lambda *args, **kwargs: "Hi"

        return client

    @classmethod
    def setUpClass(cls):
        """
        Create API client on creation of class.
        """

        cls.client = TestAgent.start()

    def testAgent(self):
        """
        Test agent via API
        """

        results = self.client.post("agent", json={"name": "test", "text": "Hello"}).json()
        self.assertEqual(results, "Hi")

    def testAgentStream(self):
        """
        Test streaming an agent via the agent API
        """

        for name in ["test", "pydantic"]:
            response = self.client.post("agent", json={"name": name, "text": "Hello", "stream": True})
            self.assertEqual(response.text, "Hi")

    def testChatStream(self):
        """
        Test streaming an agent via the OpenAI-compatible API
        """

        messages = [{"role": "user", "content": "Hello"}]
        for model in ["test", "pydantic"]:
            response = self.client.post("/v1/chat/completions", json={"messages": messages, "model": model, "stream": True})

            events = [json.loads(event[len("data: ") :]) for event in response.text.split("\n\n") if event and event != "data: [DONE]"]
            self.assertEqual([event["choices"][0]["delta"] for event in events], [{"content": "Hi"}, {}])

    def testEmpty(self):
        """
        Test empty API configuration
        """

        api = API({})

        self.assertIsNone(api.agent("junk", "test"))

    def testMessagesStream(self):
        """
        Test streaming an agent via the Anthropic-compatible API
        """

        messages = [{"role": "user", "content": "Hello"}]
        for model in ["test", "pydantic"]:
            response = self.client.post("/v1/messages", json={"messages": messages, "model": model, "stream": True})

            deltas = []
            for event in response.text.split("\n\n"):
                if event:
                    name, data = event.split("\n")
                    if name[len("event: ") :] == "content_block_delta":
                        deltas.append(json.loads(data[len("data: ") :])["delta"])

            self.assertEqual(deltas, [{"type": "text_delta", "text": "Hi"}])


class TestTool:
    """
    Class to test agent tools
    """

    def __call__(self):
        pass
