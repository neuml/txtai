"""
Smolagents agent tests
"""

import copy
import os
import sys
import tempfile
import unittest

from unittest.mock import patch

from smolagents import PythonInterpreterTool

from txtai.agent import Agent
from txtai.agent.smolagents import SmolagentsTool
from txtai.agent.tool import BashTool, ToolFactory

from .utils import SKILL


class TestSmolagents(unittest.TestCase):
    """
    Smolagents agent tests.
    """

    def testOptionalSmolagents(self):
        """
        Test agent tools and the pydantic backend work without smolagents installed
        """

        def weather(city: str) -> str:
            """
            Gets the weather for a city

            Args:
                city: city name

            Returns:
                weather
            """

            return f"sunny in {city}"

        # pylint: disable=C0415
        with patch.dict(sys.modules, {"smolagents": None}):
            # Reload txtai with smolagents unavailable, as in testoptional
            for name in list(sys.modules):
                if name == "txtai" or name.startswith("txtai."):
                    del sys.modules[name]

            from txtai import agent as optional

            # Agent and tools import without smolagents
            # pylint: disable=C0103
            OptionalAgent, OptionalToolFactory = optional.Agent, optional.ToolFactory
            self.assertIsNone(getattr(OptionalAgent, "ERROR", None))
            self.assertIsNotNone(optional.BashTool(allowed=["ls"])({"command": ["ls", tempfile.gettempdir()]}))

            # Tools only available with the smolagents backend raise an error
            self.assertNotIn("python", OptionalToolFactory.DEFAULTS)
            with self.assertRaises(ValueError):
                OptionalToolFactory.create({"tools": ["python"]})

            # The smolagents backend raises an error
            with self.assertRaises(ImportError) as error:
                OptionalAgent(llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1)

            self.assertIn('install "agent" extra', str(error.exception))

            # The pydantic backend runs default and function tools
            agent = OptionalAgent(
                backend="pydantic", tools=[weather, "defaults"], llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=5
            )
            self.assertEqual(
                sorted(agent.tools), ["bash", "edit", "glob", "grep", "read", "todowrite", "user_input", "weather", "web_search", "write"]
            )

            responses = iter(['Action:\n{"name": "weather", "arguments": {"city": "Paris"}}', "Done"])
            messages = []
            agent.process.model.llm = lambda inputs, **kwargs: messages.append(inputs) or next(responses)

            self.assertEqual(agent("What is the weather in Paris?"), "Done")
            self.assertEqual(messages[1][-1], {"role": "user", "content": "Observation: sunny in Paris"})

        # Module restoration must keep the real Agent available to other tests
        from txtai import Agent as RestoredAgent

        self.assertIs(RestoredAgent, Agent)

    def testToolsSmolagents(self):
        """
        Test txtai tools are converted to smolagents tools with the smolagents backend
        """

        agent = Agent(tools=["bash", PythonInterpreterTool()], llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1)

        # txtai tools are wrapped, smolagents tools are used as is
        self.assertIsInstance(agent.tools["bash"], SmolagentsTool)
        self.assertIsInstance(agent.tools["bash"].tool, BashTool)
        self.assertIsInstance(agent.tools["python_interpreter"], PythonInterpreterTool)

        # Wrapped tools keep the txtai tool attributes and run it
        self.assertEqual(agent.tools["bash"].allowed, ["cat", "cut", "diff", "grep", "head", "ls", "tail"])
        self.assertEqual(agent.tools["bash"].inputs, BashTool().inputs)
        self.assertEqual(agent.tools["bash"]({"command": ["ls", tempfile.gettempdir()]}), BashTool()(["ls", tempfile.gettempdir()]))

        # Copies wrap the same txtai tool
        self.assertIs(copy.copy(agent.tools["bash"]).tool, agent.tools["bash"].tool)

        # Agent runs a tool call through the wrapped tool
        responses = iter(
            ['Action:\n{"name": "bash", "arguments": {"command": ["ls", "/"]}}', 'Action:\n{"name": "final_answer", "arguments": "Done"}']
        )
        agent = Agent(tools=["bash"], llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=2)
        agent.process.model.llm = lambda *args, **kwargs: next(responses)

        with patch.object(BashTool, "forward", return_value="listing") as forward:
            self.assertEqual(agent("List files"), "Done")
            forward.assert_called_once_with(command=["ls", "/"])

    def testToolsSmolagentsName(self):
        """
        Test txtai tools with names that aren't Python identifiers are converted to smolagents tools
        """

        skill = os.path.join(tempfile.gettempdir(), "skill-name.md")
        with open(skill, "w", encoding="utf-8") as output:
            output.write(SKILL.replace("name: hello", "name: hello-world"))

        tool = ToolFactory.create({"tools": [skill]})[0]
        self.assertEqual(tool.name, "hello-world")

        # smolagents requires tool names to be valid Python identifiers
        wrapped = SmolagentsTool.create(tool)
        self.assertEqual(wrapped.name, "hello_world")
        self.assertIn("Says hello world", wrapped("say hello"))

        # Leading digits are also invalid in Python identifiers
        with open(skill, "w", encoding="utf-8") as output:
            output.write(SKILL.replace("name: hello", "name: 2-hello"))

        tool = ToolFactory.create({"tools": [skill]})[0]
        self.assertEqual(SmolagentsTool.create(tool).name, "_2_hello")

        # Reserved keywords are valid identifiers, but smolagents rejects them as tool names
        with open(skill, "w", encoding="utf-8") as output:
            output.write(SKILL.replace("name: hello", "name: class"))

        tool = ToolFactory.create({"tools": [skill]})[0]
        self.assertEqual(SmolagentsTool.create(tool).name, "_class")
