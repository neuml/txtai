"""
Agent module tests
"""

import os
import sys
import tempfile
import traceback
import unittest

from types import SimpleNamespace
from unittest.mock import patch

from smolagents import CodeAgent, ToolCallingAgent

from txtai.agent import Agent
from txtai.agent.pydanticai import PydanticProcess
from txtai.agent.tool import Tool

from .utils import SKILL

# agents.md content
AGENTS = """
Basic instructions here
"""


class TestAgent(unittest.TestCase):
    """
    Agent tests.
    """

    def testBackend(self):
        """
        Test agent backend selection
        """

        # Default backend is smolagents
        agent = Agent(llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1)
        self.assertIsInstance(agent.process, ToolCallingAgent)

        agent = Agent(backend="smolagents", llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1)
        self.assertIsInstance(agent.process, ToolCallingAgent)

        agent = Agent(backend="pydantic", llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1)
        self.assertIsInstance(agent.process, PydanticProcess)

        # Unknown backends raise an error
        with self.assertRaises(ImportError):
            Agent(backend="unknown", llm="hf-internal-testing/tiny-random-LlamaForCausalLM")

    def testCustomBackend(self):
        """
        Test resolving a custom backend
        """

        # Built-in process runner resolved by class path
        agent = Agent(backend="txtai.agent.pydanticai.PydanticProcess", llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1)
        self.assertIsInstance(agent.process, PydanticProcess)

        # Custom backends are created with the model, txtai tools and remaining options
        agent = Agent(backend="testagent.testagent.CustomProcess", llm="hf-internal-testing/tiny-random-LlamaForCausalLM", tools=["read"], option=1)
        self.assertIsInstance(agent.process, CustomProcess)
        self.assertEqual(agent.process.llm, "hf-internal-testing/tiny-random-LlamaForCausalLM")
        self.assertIsInstance(agent.tools["read"], Tool)
        self.assertEqual(agent.process.config, {"option": 1})
        self.assertEqual(agent("Hello"), "Hello")

    def testCustomBackendInvalid(self):
        """
        Test resolving an invalid backend
        """

        for backend in ["pprint.pprint", "txtai.agent.Missing"]:
            with self.subTest(backend=backend), self.assertRaises(ImportError):
                Agent(backend=backend, llm="hf-internal-testing/tiny-random-LlamaForCausalLM")

    def testExecute(self):
        """
        Test executing main agent loop
        """

        agent = Agent(llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1)

        # Patch LLM to generate answer
        agent.process.model.llm = lambda *args, **kwargs: 'Action:\n{"name": "final_answer", "arguments": "Hi"}'

        self.assertEqual(agent("Hello"), "Hi")

    def testImportError(self):
        """
        Test missing and transitive dependencies preserve their import failure
        """

        # pylint: disable=C0415
        for module in ("jinja2.sandbox",):
            with self.subTest(module=module), patch.dict(sys.modules, {module: None}):
                # Reload txtai with one dependency unavailable, as in testoptional.
                for name in list(sys.modules):
                    if name == "txtai" or name.startswith("txtai."):
                        del sys.modules[name]

                from txtai import Agent as UnavailableAgent

                with self.assertRaises(ImportError) as error:
                    UnavailableAgent()

                cause = error.exception.__cause__
                self.assertIsInstance(cause, ModuleNotFoundError)
                self.assertIs(cause, UnavailableAgent.ERROR)
                self.assertEqual(cause.name, module)
                self.assertIsNotNone(cause.__traceback__)
                self.assertIn(str(cause), "".join(traceback.format_exception(error.exception)))
                self.assertIn('install "agent" extra', str(error.exception))

            # Module restoration must keep the real Agent available to other tests.
            from txtai import Agent as RestoredAgent

            self.assertIs(RestoredAgent, Agent)

    def testInstructions(self):
        """
        Test loading an agents.md file
        """

        # Test loading instructions from file
        agents = os.path.join(tempfile.gettempdir(), "agents.md")
        with open(agents, "w", encoding="utf-8") as output:
            output.write(AGENTS)

        agent = Agent(instructions=agents, llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_iterations=1)
        agent.process.model.llm = lambda *args, **kwargs: 'Action:\n{"name": "final_answer", "arguments": "Hi"}'
        self.assertEqual(agent("Hello"), "Hi")

        # Test loading from memory
        agent = Agent(instructions=AGENTS, llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_iterations=1)
        agent.process.model.llm = lambda *args, **kwargs: 'Action:\n{"name": "final_answer", "arguments": "Hi"}'
        self.assertEqual(agent("Hello"), "Hi")

    def testMemory(self):
        """
        Test agent memory
        """

        agent = Agent(llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1, memory=5)

        # Patch LLM to generate answer
        agent.process.model.llm = lambda *args, **kwargs: 'Action:\n{"name": "final_answer", "arguments": "Hi"}'

        self.assertEqual(agent("Hello"), "Hi")
        self.assertEqual(agent("Hello"), "Hi")

        # Test that results are stored in shared memory
        self.assertEqual(len(agent.memory.get(None)), 2)

        # Test resetting shared memory
        self.assertEqual(agent("Hello", reset=True), "Hi")
        self.assertEqual(len(agent.memory.get(None)), 1)

        # Test session memory
        self.assertEqual(agent("Hello", session="session-0"), "Hi")
        self.assertEqual(len(agent.memory.get("session-0")), 1)

        # Test resetting session memory
        self.assertEqual(agent("Hello", session="session-0", reset=True), "Hi")
        self.assertEqual(len(agent.memory.get("session-0")), 1)
        self.assertEqual(len(agent.memory.get(None)), 1)

    def testMemoryStream(self):
        """
        Test agent memory stores final answers from streamed runs
        """

        # smolagents backend
        agent = Agent(llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=2, memory=5)
        agent.process.model.llm = lambda *args, **kwargs: 'Action:\n{"name": "final_answer", "arguments": "Hi"}'

        steps = list(agent("Hello", stream=True))
        self.assertEqual(steps[-1].output, "Hi")
        self.assertEqual(list(agent.memory.get(None)), [("Hello", "Hi")])

        # pydantic backend
        agent = Agent(backend="pydantic", llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1, memory=5)
        messages = []
        agent.process.model.llm = lambda inputs, **kwargs: messages.append(inputs) or "Hi"

        self.assertEqual(list(agent("Hello", stream=True)), ["Hi"])
        self.assertEqual(list(agent.memory.get(None)), [("Hello", "Hi")])

        # Streamed answers are added to future prompts
        agent("Goodbye")
        self.assertIn("User: Hello\nAssistant: Hi", messages[-1][-1]["content"])

    def testMemoryStreamChunks(self):
        """
        Test that a custom backend's text chunks form one answer in the next prompt
        """

        agent = Agent(backend="testagent.testagent.CustomProcess", memory=2)
        with patch.object(agent.process, "run", return_value=iter(["New", " York"])):
            stream = agent("Where?", stream=True)
            self.assertEqual(next(stream), "New")
            self.assertFalse(agent.memory[None])
            self.assertEqual(list(stream), [" York"])

        self.assertEqual(list(agent.memory[None]), [("Where?", "New York")])
        self.assertIn("User: Where?\nAssistant: New York", agent("When?"))

    def testMemoryStreamMixed(self):
        """
        Test that memory prefers a final step's output without changing streamed text
        """

        agent = Agent(backend="testagent.testagent.CustomProcess", memory=2)
        for step, expected in [
            (SimpleNamespace(output="New York City"), "New York City"),
            (SimpleNamespace(output=0), 0),
            (SimpleNamespace(output=False), False),
            (SimpleNamespace(output=""), ""),
            (SimpleNamespace(output=None), "New York"),
            (SimpleNamespace(), "New York"),
        ]:
            with self.subTest(step=step), patch.object(agent.process, "run", return_value=iter(["New", " York", step])):
                items = list(agent("Where?", stream=True, reset=True))

                self.assertIs(items[-1], step)
                self.assertEqual(list(agent.stream(items)), ["New", " York"])
                self.assertEqual(list(agent.memory[None]), [("Where?", expected)])

    def testMemoryStreamReset(self):
        """
        Test that completing an earlier stream cannot repopulate a reset session
        """

        for started in (False, True):
            with self.subTest(started=started):
                agent = Agent(backend="testagent.testagent.CustomProcess", memory=1)
                with patch.object(agent.process, "run", return_value=iter(["old", " answer"])):
                    stream = agent("Before", stream=True, session="chat")

                if started:
                    self.assertEqual(next(stream), "old")

                self.assertEqual(agent("After", reset=True, session="chat"), "After")
                self.assertEqual(list(stream), [" answer"] if started else ["old", " answer"])
                self.assertEqual(list(agent.memory["chat"]), [("After", "After")])

    def testMethod(self):
        """
        Test agent process methods
        """

        agent = Agent(method="code", llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_iterations=1)
        self.assertIsInstance(agent.process, CodeAgent)

    def testSkill(self):
        """
        Test running a skill from a skill.md file
        """

        skill = os.path.join(tempfile.gettempdir(), "skill.md")
        with open(skill, "w", encoding="utf-8") as output:
            output.write(SKILL)

        agent = Agent(tools=[skill], llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_iterations=1)

        self.assertIsInstance(agent.tools["hello"]("say hello"), str)

    def testStream(self):
        """
        Test converting streamed results to text
        """

        agent = Agent(llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1)
        self.assertEqual(list(agent.stream("Hi")), ["Hi"])
        self.assertEqual(list(agent.stream(["Hi", "Bye"])), ["Hi", "Bye"])


class CustomProcess:
    """
    Custom agent process runner.
    """

    def __init__(self, model, tools, **kwargs):
        self.llm = model
        self.model = self
        self.tools = {tool.name: tool for tool in tools}
        self.config = kwargs
        self.maxlength = None

    def parameters(self, maxlength):
        """
        Sets LLM inference parameters.

        Args:
            maxlength: maximum sequence length
        """

        self.maxlength = maxlength

    # pylint: disable=W0613
    def run(self, text, stream=False, **kwargs):
        """
        Runs an agent loop.

        Args:
            text: instructions to run
            stream: stream response if True
            kwargs: additional keyword arguments

        Returns:
            result
        """

        return text.strip()
