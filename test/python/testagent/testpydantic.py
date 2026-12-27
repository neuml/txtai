"""
Pydantic AI agent tests
"""

import sys
import unittest
import warnings

from typing import Literal, Union
from unittest.mock import patch

from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters

from txtai.agent import Agent
from txtai.agent.pydanticai.model import PydanticModel
from txtai.agent.pydanticai.tool import PydanticTool
from txtai.agent.tool import ToolFactory


class TestPydantic(unittest.TestCase):
    """
    Pydantic AI agent tests.
    """

    def testPydantic(self):
        """
        Test executing main agent loop with the pydantic backend
        """

        agent = Agent(backend="pydantic", llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1)

        # Test plain text answer
        agent.process.model.llm = lambda *args, **kwargs: "Hi"
        self.assertEqual(agent("Hello"), "Hi")

        # Test final_answer action format
        agent.process.model.llm = lambda *args, **kwargs: 'Action:\n{"name": "final_answer", "arguments": "Hi"}'
        self.assertEqual(agent("Hello"), "Hi")

        agent.process.model.llm = lambda *args, **kwargs: 'Action:\n{"name": "final_answer", "arguments": {"answer": "Hi"}}'
        self.assertEqual(agent("Hello"), "Hi")

        # Test streaming
        self.assertEqual(list(agent("Hello", stream=True)), ["Hi"])

    def testPydanticConfig(self):
        """
        Test pydantic backend configuration
        """

        # Test loading model from a dictionary and custom instructions
        agent = Agent(
            backend="pydantic", model={"path": "hf-internal-testing/tiny-random-LlamaForCausalLM"}, instructions="Be brief", max_iterations=1
        )

        messages = []
        agent.process.model.llm = lambda inputs, **kwargs: messages.extend(inputs) or "Hi"

        self.assertEqual(agent("Hello"), "Hi")
        self.assertEqual(messages[0], {"role": "system", "content": "Be brief"})
        self.assertEqual(messages[1]["role"], "user")

        # Test maxlength is passed to the LLM
        agent.process.model.llm = lambda inputs, **kwargs: str(kwargs["maxlength"])
        self.assertEqual(agent("Hello", maxlength=1024), "1024")

        # Code agents aren't supported
        with self.assertRaises(ValueError):
            Agent(backend="pydantic", method="code", llm="hf-internal-testing/tiny-random-LlamaForCausalLM")

    def testPydanticImportError(self):
        """
        Test the pydantic backend raises an error when Pydantic AI isn't installed
        """

        # pylint: disable=C0415
        with patch.dict(sys.modules, {"pydantic_ai": None}):
            # Reload txtai with pydantic_ai unavailable, as in testoptional
            for name in list(sys.modules):
                if name == "txtai" or name.startswith("txtai."):
                    del sys.modules[name]

            from txtai import Agent as UnavailableAgent

            with self.assertRaises(ImportError) as error:
                UnavailableAgent(backend="pydantic", llm="hf-internal-testing/tiny-random-LlamaForCausalLM")

            self.assertIn('install "agent" extra', str(error.exception))

            # smolagents backend still works without pydantic_ai
            self.assertIsNotNone(UnavailableAgent(llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1))

        # Module restoration must keep the real Agent available to other tests
        from txtai import Agent as RestoredAgent

        self.assertIs(RestoredAgent, Agent)

    def testPydanticMemory(self):
        """
        Test agent memory with the pydantic backend
        """

        agent = Agent(backend="pydantic", llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1, memory=5)

        messages = []
        agent.process.model.llm = lambda inputs, **kwargs: messages.append(inputs) or "Hi"

        self.assertEqual(agent("Hello"), "Hi")
        self.assertEqual(agent("Goodbye"), "Hi")
        self.assertEqual(len(agent.memory.get(None)), 2)

        # Prior requests are added to the prompt
        self.assertIn("User: Hello\nAssistant: Hi", messages[-1][-1]["content"])

    def testPydanticMessages(self):
        """
        Test converting Pydantic AI messages to chat messages and parsing LLM responses
        """

        agent = Agent(backend="pydantic", llm="hf-internal-testing/tiny-random-LlamaForCausalLM")
        model = agent.process.model

        # RetryPromptPart is deprecated in newer versions of Pydantic AI but still supported
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            retry = RetryPromptPart(content="Invalid arguments", tool_name="search")

        messages = model.messages(
            [
                ModelRequest(parts=[SystemPromptPart("Be brief"), SystemPromptPart("Use tools"), UserPromptPart(["Hello", "World"])]),
                ModelResponse(parts=[TextPart("Hi")]),
                ModelRequest(parts=[retry]),
                ModelResponse(parts=[ToolCallPart(tool_name="search", args={"query": "txtai"}, tool_call_id="1")]),
                ModelRequest(parts=[ToolReturnPart(tool_name="search", content="results", tool_call_id="1")]),
            ],
            ModelRequestParameters(),
        )

        # Consecutive messages with the same role are merged
        self.assertEqual(messages[0], {"role": "system", "content": "Be brief\n\nUse tools"})
        self.assertEqual(messages[1], {"role": "user", "content": "Hello\nWorld"})
        self.assertEqual(messages[2], {"role": "assistant", "content": "Hi"})
        self.assertEqual(messages[3]["role"], "user")
        self.assertIn("Invalid arguments", messages[3]["content"])
        self.assertEqual(messages[4], {"role": "assistant", "content": 'Action:\n{"name": "search", "arguments": {"query": "txtai"}}'})
        self.assertEqual(messages[5], {"role": "user", "content": "Observation: results"})

        # Tool calls that aren't JSON objects are sent back to the model to retry
        part = model.parse('Action:\n["search"]')
        self.assertEqual((part.tool_name, part.args), ("", '["search"]'))

    def testPydanticOutput(self):
        """
        Test structured output with the pydantic backend
        """

        agent = Agent(backend="pydantic", llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=5, output_type=int)

        # LLM that answers with plain text, then calls the final result tool
        responses = iter(["Five", 'Action:\n{"name": "final_result", "arguments": {"response": 5}}'])

        messages = []
        agent.process.model.llm = lambda inputs, **kwargs: messages.append(inputs) or next(responses)

        self.assertEqual(agent("Pick a number"), 5)

        # Final result tools are described in the system prompt
        self.assertIn("call one of the final result tools", messages[0][0]["content"])
        self.assertIn("- final_result:", messages[0][0]["content"])

        # Plain text answers are sent back to the LLM with validation feedback
        self.assertEqual(messages[1][2], {"role": "assistant", "content": "Five"})
        self.assertEqual(messages[1][3]["role"], "user")

    def testPydanticSteps(self):
        """
        Test the pydantic backend stops once max steps is reached
        """

        def search(query: str) -> str:
            """
            Runs a search

            Args:
                query: search query

            Returns:
                search results
            """

            return query

        agent = Agent(backend="pydantic", tools=[search], llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=2)

        # LLM that never stops calling tools
        agent.process.model.llm = lambda *args, **kwargs: 'Action:\n{"name": "search", "arguments": {"query": "txtai"}}'

        with self.assertRaises(UsageLimitExceeded):
            agent("Hello")

    def testPydanticTools(self):
        """
        Test tool calling with the pydantic backend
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

        agent = Agent(backend="pydantic", tools=[weather, "defaults"], llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=5)

        # Tools dictionary has the original tools
        self.assertEqual(agent.tools["weather"]("Paris"), "sunny in Paris")
        self.assertIn("bash", agent.tools)

        # LLM that calls a tool, sends an invalid tool call, then answers with the tool result
        responses = iter(
            [
                'Action:\n{"name": "weather", "arguments": {"city": "Paris"}}\nObservation: rainy',
                "Action:\n{invalid",
                "Done",
            ]
        )

        messages = []
        agent.process.model.llm = lambda inputs, **kwargs: messages.append(inputs) or next(responses)

        self.assertEqual(agent("What is the weather in Paris?"), "Done")

        # Tools are described in the system prompt
        self.assertIn("- weather: Gets the weather for a city", messages[0][0]["content"])
        self.assertIn('"city": {"type": "string", "description": "city name"}', messages[0][0]["content"])

        # Tool call and result are sent back to the LLM, generated observations are ignored
        self.assertEqual(messages[1][-2], {"role": "assistant", "content": 'Action:\n{"name": "weather", "arguments": {"city": "Paris"}}'})
        self.assertEqual(messages[1][-1], {"role": "user", "content": "Observation: sunny in Paris"})

        # Invalid tool calls are sent back to the LLM to retry
        self.assertEqual(messages[2][-1]["role"], "user")
        self.assertIn("Unknown tool name", messages[2][-1]["content"])

    def testPydanticToolSchema(self):
        """
        Test building a JSON schema from tool inputs
        """

        schema = PydanticTool.schema(
            {
                "query": {"type": "string", "description": "search query"},
                "limit": {"type": "integer", "description": "max results", "nullable": True},
                "data": {"type": "any", "description": "any data"},
                "order": {"type": "string", "description": "sort order", "enum": ["asc", "desc"]},
            }
        )

        self.assertEqual(
            schema,
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "search query"},
                    "limit": {"type": "integer", "description": "max results"},
                    "data": {"description": "any data"},
                    "order": {"type": "string", "enum": ["asc", "desc"], "description": "sort order"},
                },
                "required": ["query", "data", "order"],
            },
        )

    def testPydanticToolUnionTypes(self):
        """
        Test building a JSON schema from tool inputs with list-valued union types
        """

        types = ["integer", "string"]
        schema = PydanticTool.schema(
            {
                "identifier": {"type": types, "description": "record id or slug"},
                "mode": {"type": ["string", "integer"], "enum": ["fast", 1], "description": "search mode"},
                "ids": {"type": ["array", "object"], "nullable": True, "description": "ids to filter on"},
                "duplicate": {"type": ["array", "array"], "description": "deduplicated array"},
                "single": {"type": ["string"], "description": "single-element type list"},
                "mixed": {"type": ["audio", "string"], "description": "unknown union member"},
                "anytype": {"type": ["string", "any"], "description": "unconstrained union"},
                "empty": {"type": [], "description": "empty type list"},
            }
        )

        self.assertEqual(
            schema,
            {
                "type": "object",
                "properties": {
                    "identifier": {"type": ["integer", "string"], "description": "record id or slug"},
                    "mode": {"type": ["string", "integer"], "enum": ["fast", 1], "description": "search mode"},
                    "ids": {"type": ["array", "object"], "description": "ids to filter on"},
                    "duplicate": {"type": "array", "description": "deduplicated array"},
                    "single": {"type": "string", "description": "single-element type list"},
                    "mixed": {"description": "unknown union member"},
                    "anytype": {"description": "unconstrained union"},
                    "empty": {"description": "empty type list"},
                },
                "required": ["identifier", "mode", "duplicate", "single", "mixed", "anytype", "empty"],
            },
        )

        # Returned type lists do not alias the original input config
        schema["properties"]["identifier"]["type"].append("boolean")
        self.assertEqual(types, ["integer", "string"])

        # End-to-end: typed Python tools keep union and mixed-Literal types in PydanticTool and prompt instructions
        # pylint: disable=W0613
        def search(
            identifier: Union[int, str],
            mode: Literal["fast", 1] = "fast",
            ids: Union[list[int], dict] = None,
            items: Union[list[int], list[str]] = None,
        ) -> str:
            """
            Runs a search

            Args:
                identifier: record id or slug
                mode: search mode
                ids: ids to filter on
                items: item lists

            Returns:
                search results
            """

            return str(identifier)

        tool = ToolFactory.create({"tools": [search]})[0]
        pydantictool = PydanticTool.create(tool)
        self.assertEqual(
            pydantictool.tool_def.parameters_json_schema,
            {
                "type": "object",
                "properties": {
                    "identifier": {"type": ["integer", "string"], "description": "record id or slug"},
                    "mode": {"type": ["string", "integer"], "enum": ["fast", 1], "description": "search mode"},
                    "ids": {"type": ["array", "object"], "description": "ids to filter on"},
                    "items": {"type": "array", "description": "item lists"},
                },
                "required": ["identifier"],
            },
        )

        instructions = PydanticModel.instructions(None, [pydantictool.tool_def], True)
        self.assertIn('"identifier": {"type": ["integer", "string"], "description": "record id or slug"}', instructions)
        self.assertIn('"mode": {"type": ["string", "integer"], "enum": ["fast", 1], "description": "search mode"}', instructions)
        self.assertEqual(pydantictool.function(identifier=42), "42")
        self.assertEqual(pydantictool.function(identifier="slug"), "slug")
