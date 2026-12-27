"""
OpenAI API module tests
"""

import json
import os
import tempfile
import time
import unittest

from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from txtai.api import application
from txtai.api.routers import openai

# pylint: disable=C0411
from utils import Utils

# API Configuration
CONFIG = """
# Enable OpenAI-compatible API
openai: True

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

# Text to speech
texttospeech:

# Transcription
transcription:

# Workflow
workflow:
    echo:
        tasks:
            - task: console
"""


class TestOpenAI(unittest.TestCase):
    """
    Tests for OpenAI-compatible API endpoint for txtai.
    """

    @staticmethod
    @patch.dict(os.environ, {"CONFIG": os.path.join(tempfile.gettempdir(), "testopenai.yml"), "API_CLASS": "txtai.api.API"})
    def start():
        """
        Starts a mock FastAPI client.
        """

        config = os.path.join(tempfile.gettempdir(), "testopenai.yml")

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

        cls.client = TestOpenAI.start()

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

    def testChatAgent(self):
        """
        Test a chat completion with an agent
        """

        response = self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hello"}], "model": "hello"}).json()

        self.assertEqual(response["choices"][0]["message"]["content"], "Hi")

    def testChatContentParts(self):
        """
        Test a chat completion with structured content parts
        """

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hello"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
                    {"type": "text", "text": "World"},
                ],
            }
        ]

        # Non-LLM backends receive extracted text
        response = self.client.post("/v1/chat/completions", json={"messages": messages, "model": "echo"}).json()
        self.assertEqual(response["choices"][0]["message"]["content"], "Hello\nWorld")

        response = self.client.post("/v1/chat/completions", json={"messages": messages, "model": "segmentation"}).json()
        self.assertEqual(response["choices"][0]["message"]["content"], "Hello\nWorld")

        # Structured JSON payloads are preserved and returned as JSON
        for payload in [{"key": "value"}, [{"key": "value"}]]:
            response = self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": payload}], "model": "echo"}).json()
            self.assertEqual(response["choices"][0]["message"]["content"], payload)

        # Default LLM receives the original structured messages unchanged
        llm = MagicMock(return_value="Hi")
        with patch.dict(application.get().pipelines, {"llm": llm}):
            response = self.client.post("/v1/chat/completions", json={"messages": messages, "model": "llm"}).json()
            self.assertEqual(response["choices"][0]["message"]["content"], "Hi")
            self.assertEqual(llm.call_args.args[0], messages)

            # Null content is accepted without failing message extraction
            nullmessages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": None}]
            response = self.client.post("/v1/chat/completions", json={"messages": nullmessages, "model": "llm"}).json()
            self.assertEqual(response["choices"][0]["message"]["content"], "Hi")
            self.assertEqual(llm.call_args.args[0], nullmessages)

    def testChatLatestMessage(self):
        """
        Test a chat completion with multiple messages
        """

        response = self.client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant"},
                    {"role": "user", "content": "Hello"},
                ],
                "model": "segmentation",
            },
        ).json()

        self.assertEqual(response["choices"][0]["message"]["content"], "Hello")

    def testChatLLM(self):
        """
        Test a chat completion with a LLM
        """

        response = self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hello"}], "model": "llm"}).json()

        self.assertIsNotNone(response["choices"][0]["message"]["content"])

    def testChatMaxTokens(self):
        """
        Test a chat completion with the deprecated max_tokens parameter
        """

        messages = [{"role": "user", "content": "Hello"}]

        llm = MagicMock(return_value="Hi")
        with patch.dict(application.get().pipelines, {"llm": llm}):
            # max_tokens sets the max length when max_completion_tokens isn't set
            self.client.post("/v1/chat/completions", json={"messages": messages, "model": "llm", "max_tokens": 50})
            self.assertEqual(llm.call_args.kwargs["maxlength"], 50)

            # max_completion_tokens takes precedence over max_tokens
            self.client.post("/v1/chat/completions", json={"messages": messages, "model": "llm", "max_completion_tokens": 100, "max_tokens": 50})
            self.assertEqual(llm.call_args.kwargs["maxlength"], 100)

    def testChatPipeline(self):
        """
        Test a chat completion with a pipeline
        """

        response = self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hello"}], "model": "segmentation"}).json()

        self.assertEqual(response["choices"][0]["message"]["content"], "Hello")

    def testChatResponseFormat(self):
        """
        Test that a chat completion follows the OpenAI response format
        """

        response = self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hello"}], "model": "segmentation"}).json()

        self.assertEqual(response["object"], "chat.completion")
        self.assertEqual(response["choices"][0]["index"], 0)
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")

        # Creation time is a Unix timestamp in seconds
        self.assertLessEqual(response["created"], time.time())

    def testChatSearch(self):
        """
        Test a chat completion with an embeddings search
        """

        response = self.client.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "feel good story"}], "model": "embeddings"}
        ).json()

        self.assertEqual(response["choices"][0]["message"]["content"], self.data[4])

    def testChatSearchStream(self):
        """
        Test a streaming chat completion with an embeddings search and a max completion tokens setting
        """

        messages = [{"role": "user", "content": "feel good story"}]
        response = self.client.post(
            "/v1/chat/completions", json={"messages": messages, "model": "embeddings", "max_completion_tokens": 50, "stream": True}
        )

        events = [json.loads(event[len("data: ") :]) for event in response.text.split("\n\n") if event and event != "data: [DONE]"]
        self.assertEqual([event["choices"][0]["delta"] for event in events], [{"content": self.data[4]}, {}])

    def testChatStream(self):
        """
        Test a chat completion with a LLM
        """

        response = self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hello"}], "model": "llm", "stream": True})

        self.assertGreater(len(response.text.split("\n\n")), 0)

    def testChatStreamFormat(self):
        """
        Test that a streaming chat completion follows the OpenAI chunk format
        """

        response = self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hello"}], "model": "llm", "stream": True})

        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))

        events = [event[len("data: ") :] for event in response.text.split("\n\n") if event]
        self.assertEqual(events[-1], "[DONE]")

        # All chunks share one id, and only the last one has a finish reason
        chunks = [json.loads(event) for event in events[:-1]]
        self.assertEqual(len({chunk["id"] for chunk in chunks}), 1)
        self.assertEqual({chunk["choices"][0]["index"] for chunk in chunks}, {0})
        self.assertEqual([chunk["choices"][0]["finish_reason"] for chunk in chunks], [None] * (len(chunks) - 1) + ["stop"])
        self.assertLessEqual(chunks[0]["created"], time.time())

    def testChatWorkflow(self):
        """
        Test a chat completion with a workflow
        """

        response = self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hello"}], "model": "echo"}).json()

        self.assertEqual(response["choices"][0]["message"]["content"], "Hello")

    def testChatWorkflowStream(self):
        """
        Test a streaming chat completion with a workflow and a max completion tokens setting
        """

        messages = [{"role": "user", "content": "Hello"}]
        response = self.client.post("/v1/chat/completions", json={"messages": messages, "model": "echo", "max_completion_tokens": 50, "stream": True})

        events = [json.loads(event[len("data: ") :]) for event in response.text.split("\n\n") if event and event != "data: [DONE]"]
        self.assertEqual([event["choices"][0]["delta"] for event in events], [{"content": "Hello"}, {}])

    def testEmbeddings(self):
        """
        Test generating embeddings vectors
        """

        response = self.client.post("/v1/embeddings", json={"input": "text to embed", "model": "nli-mpnet-base-v2"}).json()

        self.assertEqual(len(response["data"][0]["embedding"]), 768)

    def testSpeech(self):
        """
        Test generating speech for input text
        """

        response = self.client.post(
            "/v1/audio/speech", json={"model": "tts", "input": "text to speak", "voice": "default", "response_format": "wav"}
        ).content

        self.assertTrue(response[0:4] == b"RIFF")

    def testTranscribe(self):
        """
        Test audio to text transcription
        """

        path = Utils.PATH + "/Make_huge_profits.wav"
        with open(path, "rb") as f:
            text = self.client.post("/v1/audio/transcriptions", files={"file": f}).json()["text"]
            self.assertEqual(text, "Make huge profits without working make up to one hundred thousand dollars a day")

            f.seek(0)
            response = self.client.post("/v1/audio/transcriptions", files={"file": f}, data={"response_format": "text"})
            self.assertEqual(response.text, text)

    def testTranslate(self):
        """
        Test audio translation
        """

        path = Utils.PATH + "/Make_huge_profits.wav"
        with open(path, "rb") as f:
            text = self.client.post("/v1/audio/translations", files={"file": f}).json()["text"]
            self.assertEqual(text, "Make huge profits without working make up to one hundred thousand dollars a day")

            f.seek(0)
            response = self.client.post("/v1/audio/translations", files={"file": f}, data={"response_format": "text"})
            self.assertEqual(response.text, text)


class TestOpenAIEmpty(unittest.TestCase):
    """
    Tests for OpenAI router empty search and workflow results.
    """

    @classmethod
    def setUpClass(cls):
        app = FastAPI()
        app.include_router(openai.router)
        cls.client = TestClient(app)

    def testChatSearchEmpty(self):
        """
        Test a chat completion when an embeddings search returns no results
        """

        app = MagicMock(agents={}, pipelines={}, workflows={})
        app.search.return_value = []

        with patch.object(application, "get", return_value=app):
            response = self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "no match"}], "model": "embeddings"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["choices"][0]["message"]["content"], "")

    def testChatWorkflowEmpty(self):
        """
        Test a chat completion when a workflow yields no results
        """

        app = MagicMock(agents={}, pipelines={}, workflows={"echo": MagicMock()})
        app.workflow.return_value = iter([])

        with patch.object(application, "get", return_value=app):
            response = self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hello"}], "model": "echo"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["choices"][0]["message"]["content"], "")
