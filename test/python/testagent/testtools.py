"""
Agent tool tests
"""

import os
import tempfile
import unittest

from threading import Thread
from unittest.mock import patch

from datetime import datetime
from enum import Enum
from typing import Any, Literal, Optional, Tuple, Union

import torch

from smolagents import tool as smoltool

from txtai.agent import Agent
from txtai.agent.tool import BashTool, DocstringError, QuestionTool, Tool, ToolFactory, ToolSchema, TypeHintError, WebSearchTool
from txtai.embeddings import Embeddings
from txtai.pipeline import Textractor


class TestTools(unittest.TestCase):
    """
    Agent tool tests.
    """

    def testToolsBase(self):
        """
        Test the txtai tool base class
        """

        class Echo(Tool):
            """
            Echo tool
            """

            def __init__(self):
                self.name = "echo"
                self.description = "Echoes text"
                self.inputs = {"text": {"type": "string", "description": "text"}}
                self.output = "string"
                super().__init__()

            # pylint: disable=C0116,W0221
            def forward(self, text):
                return text

        # Inputs can be passed as positional, keyword or a single dictionary of named inputs
        tool = Echo()
        self.assertEqual(tool("a"), "a")
        self.assertEqual(tool(text="b"), "b")
        self.assertEqual(tool({"text": "c"}), "c")

        # Dictionaries that aren't named inputs are passed through
        self.assertEqual(tool({"other": 1}), {"other": 1})

        # Tools must set all parameters
        # pylint: disable=W0223
        class Missing(Tool):
            """
            Tool missing a description
            """

            def __init__(self):
                self.name = "missing"
                self.inputs = {}
                self.output = "any"
                super().__init__()

        with self.assertRaises(TypeError):
            Missing()

        # Forward must be implemented
        tool = Tool.__new__(Tool)
        with self.assertRaises(NotImplementedError):
            tool.forward()

    def testToolsBashAllowedEmpty(self):
        """
        Test an empty allowed commands list permits no commands
        """

        # An empty allow list is an explicit choice and must be honored, not replaced by the defaults
        self.assertEqual(BashTool(allowed=[]).allowed, [])

        # No command runs when nothing is allowed
        self.assertIsNone(BashTool(allowed=[])(["cat", "file.txt"]))

        # The defaults still apply when allowed isn't set, including an explicit None
        self.assertEqual(BashTool().allowed, ["cat", "cut", "diff", "grep", "head", "ls", "tail"])
        self.assertEqual(BashTool(allowed=None).allowed, ["cat", "cut", "diff", "grep", "head", "ls", "tail"])

    @patch("subprocess.run")
    def testToolsBashEncoding(self, run):
        """
        Test bash tool decodes subprocess output as UTF-8 instead of the locale encoding
        """

        run.return_value.stdout = "output"

        tool = BashTool(allowed=["cat"])
        tool(["cat", "file.txt"])

        # Subprocess output must be decoded as UTF-8, not left to the locale's default encoding
        self.assertEqual(run.call_args.kwargs.get("encoding"), "utf-8")

    def testToolsBashError(self):
        """
        Test bash tool returns error messages from failed commands
        """

        missing = os.path.join(tempfile.gettempdir(), "bashmissing.txt")
        tool = ToolFactory.default("bash")

        # Error must be returned, otherwise a missing file looks the same as an empty file
        self.assertIn(missing, tool(["cat", missing]))

        # Output is kept when only part of a command fails
        path = os.path.join(tempfile.gettempdir(), "bashfound.txt")
        with open(path, "w", encoding="utf-8") as output:
            output.write("found")

        output = tool(["cat", path, missing])
        self.assertTrue(output.startswith("found"))
        self.assertIn(missing, output)

        # Commands that find nothing aren't errors
        self.assertEqual(tool(["grep", "nomatch", path]), "")

    def testToolsBashInvalidEncoding(self):
        """
        Test bash tool returns command output that isn't valid UTF-8
        """

        path = os.path.join(tempfile.gettempdir(), "bashencoding.txt")
        tool = ToolFactory.default("bash")

        # Command output that ends in the middle of a multi-byte character
        with open(path, "wb") as output:
            output.write("café menu".encode("utf-8"))

        self.assertEqual(tool(["head", "-c", "4", path]), "caf\ufffd")

        # File with a different encoding
        with open(path, "wb") as output:
            output.write("café menu".encode("latin-1"))

        self.assertEqual(tool(["cat", path]), "caf\ufffd menu")

    def testToolsBashStdin(self):
        """
        Test default bash tool doesn't block reading stdin
        """

        tool = ToolFactory.default("bash")

        # Replace stdin with a pipe that never reaches EOF, simulating a long-lived
        # parent process (i.e. an API service) that keeps stdin open
        read, write = os.pipe()
        stdin = os.dup(0)

        result = {}

        try:
            os.dup2(read, 0)

            # `cat` with no file arguments reads stdin - run in a thread to avoid blocking the test suite
            thread = Thread(target=lambda: result.update(output=tool(["cat"])), daemon=True)
            thread.start()
            thread.join(timeout=30)
        finally:
            os.dup2(stdin, 0)
            for descriptor in (stdin, read, write):
                os.close(descriptor)

        # Command must return and not block forever reading stdin
        self.assertFalse(thread.is_alive())
        self.assertEqual(result["output"], "")

    def testToolsBashTimeout(self):
        """
        Test bash tool commands are stopped once they exceed the timeout
        """

        tool = BashTool(allowed=["sleep"], timeout=1)

        self.assertIn("timed out", tool(["sleep", "30"]))

        # Timeout is disabled when set to None
        self.assertIsNone(BashTool(timeout=None).timeout)

    def testToolsBasic(self):
        """
        Test adding basic function tools
        """

        class DateTime:
            """
            Date time instance
            """

            def __call__(self, iso):
                """
                Gets the current date and time

                Args:
                    iso: date will be converted to iso format if True

                Returns:
                    current date and time
                """

                return datetime.today().isoformat() if iso else datetime.today()

        today = {"name": "today", "description": "Gets the current date and time", "target": DateTime()}

        def current(iso: str) -> str:
            """
            Gets the current date and time

            Args:
                iso: date will be converted to iso format if True

            Returns:
                current date and time
            """

            return datetime.today().isoformat() if iso else datetime.today()

        agent = Agent(tools=[today, current, "websearch"], llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1)

        self.assertIsNotNone(agent)
        self.assertIsInstance(agent.tools["today"](True), str)
        self.assertIsInstance(agent.tools["current"](True), str)

    def testToolsConfig(self):
        """
        Test function tool name and description from a dictionary configuration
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

        tool = ToolFactory.create({"tools": [{"name": "websearcher", "description": "Searches the web", "target": search}]})[0]
        self.assertEqual(tool.name, "websearcher")
        self.assertEqual(tool.description, "Searches the web")
        self.assertEqual(tool("txtai"), "txtai")

    def testToolsConfigDocstring(self):
        """
        Test a dictionary configuration describes a function without a docstring
        """

        config = {"name": "greet", "description": "Returns a greeting", "target": lambda: "hello"}

        tool = ToolFactory.create({"tools": [config]})[0]
        self.assertEqual(tool.description, "Returns a greeting")
        self.assertEqual(tool(), "hello")

    def testToolsDefaults(self):
        """
        Test default toolkit tools
        """

        agent = Agent(tools=["defaults"], llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1)

        # Working directory
        work = tempfile.gettempdir()

        # Test file
        path = os.path.join(work, "agent_tools.txt")
        agent.tools["write"](path, "hello world")

        # Test default tools
        self.assertIsNotNone(agent.tools["bash"](["ls", work]))
        self.assertGreater(len(agent.tools["glob"](work)), 0)
        self.assertGreater(len(agent.tools["grep"]("world", "*")), 0)
        self.assertEqual(agent.tools["todowrite"]("plan"), "plan")

        agent.tools["edit"](path, "hello", "goodbye")
        self.assertEqual(agent.tools["read"](path), "goodbye world".strip())

        # Test dynamic default tool creation
        tool = ToolFactory.default("bash")
        self.assertEqual(tool.name, "bash")
        self.assertIsNot(tool, ToolFactory.default("bash"))

    def testToolsDocstring(self):
        """
        Test function tools without complete type hints are created from documentation
        """

        def untyped(city):
            """
            Gets the weather for a city

            Args:
                city: city name
            """

            return f"sunny in {city}"

        def noreturn(city: str):
            """
            Gets the weather for a city

            Args:
                city: city name
            """

            return f"sunny in {city}"

        for function in [untyped, noreturn]:
            tool = ToolFactory.create({"tools": [function]})[0]
            self.assertEqual(tool.name, function.__name__)
            self.assertEqual(tool("Paris"), "sunny in Paris")

    def testToolsEditCRLF(self):
        """
        Test the edit tool preserves CRLF line endings
        """

        # Test file with CRLF line endings
        path = os.path.join(tempfile.gettempdir(), "agent_tools_crlf.txt")
        with open(path, "wb") as f:
            f.write(b"hello\r\nworld\r\n")

        # Editing a word must not rewrite the line endings of untouched lines
        ToolFactory.default("edit")(path, "hello", "bye")
        with open(path, "rb") as f:
            self.assertEqual(f.read(), b"bye\r\nworld\r\n")

        # Multi-line edits with LF line breaks must match and keep CRLF line endings
        ToolFactory.default("edit")(path, "bye\nworld\n", "hello\nthere\nworld\n")
        with open(path, "rb") as f:
            self.assertEqual(f.read(), b"hello\r\nthere\r\nworld\r\n")

        # A single-line search already matches, but inserted lines must also use CRLF
        ToolFactory.default("edit")(path, "there", "one\ntwo")
        with open(path, "rb") as f:
            self.assertEqual(f.read(), b"hello\r\none\r\ntwo\r\nworld\r\n")

        # An LF search can match the second byte of CRLF. Do not leave a stray CR.
        ToolFactory.default("edit")(path, "\ntwo", "\r\nsecond")
        with open(path, "rb") as f:
            self.assertEqual(f.read(), b"hello\r\none\r\nsecond\r\nworld\r\n")

        # Keep exact LF matches in a mixed file literal
        with open(path, "wb") as f:
            f.write(b"hello\r\none\ntwo\n")
        ToolFactory.default("edit")(path, "one\ntwo", "three\nfour")
        with open(path, "rb") as f:
            self.assertEqual(f.read(), b"hello\r\nthree\nfour\n")

    def testToolsEditEmptySearch(self):
        """
        Test the edit tool rejects an empty search string
        """

        path = os.path.join(tempfile.gettempdir(), "agent_tools_empty.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("hello world\n")

        # An empty search string must raise an error and leave the file unchanged
        with self.assertRaises(ValueError):
            ToolFactory.default("edit")(path, "", "bye")

        with open(path, "r", encoding="utf-8") as f:
            self.assertEqual(f.read(), "hello world\n")

    def testToolsEmbeddings(self):
        """
        Test adding Embeddings as a tool
        """

        embeddings = Embeddings()
        embeddings.index(["test"])

        # Generate temp file path and save
        index = os.path.join(tempfile.gettempdir(), "embeddings.agent")
        embeddings.save(index)

        embeddings1 = {
            "name": "embeddings1",
            "description": "Searches a test database",
            "target": embeddings,
        }

        embeddings2 = {"name": "embeddings2", "description": "Searches a test database", "path": index}

        agent = Agent(tools=[embeddings1, embeddings2], llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1)

        self.assertIsNotNone(agent)
        self.assertIsInstance(agent.tools["embeddings1"]("test"), list)

    def testToolsGlobBrackets(self):
        """
        Test the glob tool finds existing paths with brackets in the name
        """

        with tempfile.TemporaryDirectory() as work:
            directory = os.path.join(work, "[slug]")
            path, other = os.path.join(directory, "page.txt"), os.path.join(work, "1.txt")

            os.makedirs(directory)
            for name in (path, other):
                with open(name, "w", encoding="utf-8") as f:
                    f.write("hello world\n")

            # Existing paths with brackets are found, glob patterns still work
            tool = ToolFactory.default("glob")
            for files, result in ((path, path), (directory, path), (os.path.join(work, "[0-9].txt"), other)):
                self.assertEqual(tool(files), [result])

    def testToolsGrepBrackets(self):
        """
        Test the grep tool searches existing paths with brackets in the name
        """

        with tempfile.TemporaryDirectory() as work:
            directory = os.path.join(work, "[slug]")
            path, other = os.path.join(directory, "page.txt"), os.path.join(work, "1.txt")

            os.makedirs(directory)
            for name in (path, other):
                with open(name, "w", encoding="utf-8") as f:
                    f.write("hello world\n")

            # Existing paths with brackets are found, glob patterns still work
            tool = ToolFactory.default("grep")
            for files, result in ((path, path), (directory, path), (os.path.join(work, "[0-9].txt"), other)):
                self.assertEqual(tool("world", files), {result: ["hello world\n"]})

    def testToolsGrepUnreadable(self):
        """
        Test the grep tool skips a file it is not allowed to read
        """

        with tempfile.TemporaryDirectory() as work:
            for name in ("a.txt", "b.txt"):
                with open(os.path.join(work, name), "w", encoding="utf-8") as f:
                    f.write("hello world\n")

            # Matches found in readable files must survive an unreadable file
            unreadable = os.path.join(work, "b.txt")
            os.chmod(unreadable, 0o000)

            try:
                if os.access(unreadable, os.R_OK):
                    self.skipTest("File permissions are not enforced for this user")

                result = ToolFactory.default("grep")("world", work)
                self.assertEqual(result, {os.path.join(work, "a.txt"): ["hello world\n"]})
            finally:
                os.chmod(unreadable, 0o644)

    def testToolsHints(self):
        """
        Test tools created from type hints match the inputs smolagents creates
        """

        # pylint: disable=W0613
        def search(query: str, limit: int = 5, tags: list[str] = None, data=None, scale: Optional[float] = None) -> list:
            """
            Runs a search

            Args:
                query: search query
                limit: maximum results
                tags: tags to filter on
                data: extra data
                scale: optional score scale

            Returns:
                search results
            """

            return [query]

        # pylint: disable=W0613
        def anydata(query: str, data: Any = None, limit: int = 5, scale: Optional[float] = None, ids: Union[list[int], dict] = None) -> str:
            """
            Runs a search

            Args:
                query: search query
                data: extra data
                limit: maximum results
                scale: optional score scale
                ids: ids to filter on

            Returns:
                search results
            """

            return query

        def noinputs() -> int:
            """
            Returns a number
            """

            return 1

        def noreturn():
            """
            Does nothing
            """

        def anyoutput(query: str) -> Any:
            """
            Runs a search

            Args:
                query: search query

            Returns:
                search results
            """

            return query

        def unionoutput(query: str) -> Union[int, str]:
            """
            Runs a search

            Args:
                query: search query

            Returns:
                search results
            """

            return query

        for function in [anydata, noinputs, noreturn, anyoutput, unionoutput]:
            with self.subTest(function=function.__name__):
                tool, expected = ToolFactory.create({"tools": [function]})[0], smoltool(function)
                self.assertIsInstance(tool, Tool)
                self.assertEqual(
                    (tool.name, tool.description, tool.output),
                    (expected.name, expected.description, expected.output_type),
                )

                # Input keys are compared in order since they are rendered into prompts
                self.assertEqual([list(x.items()) for x in tool.inputs.values()], [list(x.items()) for x in expected.inputs.values()])
                self.assertEqual(list(tool.inputs), list(expected.inputs))

        # Inputs missing a type hint fall back to the docstring
        tool = ToolFactory.create({"tools": [search]})[0]
        self.assertEqual(tool.inputs, {"query": {"type": "any", "description": "search query"}})
        self.assertEqual(tool("txtai"), ["txtai"])

    def testToolsQuestion(self):
        """
        Test the question tool asks the user
        """

        tool = ToolFactory.create({"tools": ["question"]})[0]
        self.assertIsInstance(tool, QuestionTool)
        self.assertEqual(tool.name, "user_input")

        with patch("builtins.input", return_value="Paris") as prompt:
            self.assertEqual(tool("Which city?"), "Paris")
            prompt.assert_called_once_with("Which city? => Type your answer here:")

    def testToolsReadNonexistent(self):
        """
        Test the read tool raises FileNotFoundError when a file does not exist
        """

        # Reading a non-existent file must raise FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            ToolFactory.default("read")(os.path.join(tempfile.gettempdir(), "does_not_exist_file.txt"))

    def testToolsReadText(self):
        """
        Test the read tool returns text file content unchanged
        """

        # Source file with indentation and characters that look like HTML markup
        content = 'def compare(a, b):\n    if a<b:\n        return "<b>less</b> &amp; done"\n\n\n\n    return None\n'

        path = os.path.join(tempfile.gettempdir(), "agent_tools_read.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

        tool = ToolFactory.default("read")
        self.assertEqual(tool(path), content)

        # HTML files still use text extraction
        path = os.path.join(tempfile.gettempdir(), "agent_tools_read.html")
        with open(path, "w", encoding="utf-8") as f:
            f.write("<html><body><h1>Title</h1><p>Text</p></body></html>")

        self.assertEqual(tool(path), "# Title\nText")

        # Binary files also use text extraction
        path = os.path.join(tempfile.gettempdir(), "agent_tools_read.bin")
        for data in [b"\x00\x01\x02", b"\xff\xfe\xfd"]:
            with open(path, "wb") as f:
                f.write(data)

            self.assertIsNone(tool.text(path))

    def testToolsReadTextBackend(self):
        """
        Test the read tool detects HTML using the textractor file to HTML backend
        """

        # Text file with HTML content is parsed with text extraction
        path = os.path.join(tempfile.gettempdir(), "agent_tools_read_backend.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("<html><body><p>Line 1</p>\n\n\n\n<p>Line 2</p></body></html>\n")

        tool = ToolFactory.default("read")
        self.assertEqual(tool(path), "Line 1\nLine 2")

        # Without a backend, the textractor pipeline reads the file. Test both Unix and Windows line endings.
        tool.textractor = Textractor(backend=None)
        for data in [b"Line 1\n\n\n\nLine 2\n", b"Line 1\r\n\r\n\r\n\r\nLine 2\r\n"]:
            with open(path, "wb") as f:
                f.write(data)

            self.assertEqual(tool(path), "Line 1\n\nLine 2")

    def testToolsSchema(self):
        """
        Test JSON schemas built from type hints and docstrings
        """

        class Color(Enum):
            """
            Colors
            """

            RED = "red"
            BLUE = "blue"

        # pylint: disable=W0613,R0917
        def search(
            query: str,
            mode: Literal["fast", 1],
            color: Color,
            pair: tuple[int, str],
            scores: dict[str, float],
            kind: str = "web",
            limit: int | None = None,
        ) -> list[str]:
            """
            Runs a search

            Args:
                query: search query
                    spanning two lines
                mode: search mode
                color: color filter
                pair: id and label
                scores: scores by id
                kind (str): search kind (choices: ["web", "news"])
                limit: maximum results

            Returns:
                search results
            """

            return [query]

        self.assertEqual(
            ToolSchema.create(search),
            {
                "name": "search",
                "description": "Runs a search",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "search query spanning two lines"},
                        "mode": {"type": ["string", "integer"], "enum": ["fast", 1], "description": "search mode"},
                        "color": {"type": "string", "enum": ["red", "blue"], "description": "color filter"},
                        "pair": {"type": "array", "prefixItems": [{"type": "integer"}, {"type": "string"}], "description": "id and label"},
                        "scores": {"type": "object", "additionalProperties": {"type": "number"}, "description": "scores by id"},
                        "kind": {"type": "string", "enum": ["web", "news"], "description": "search kind"},
                        "limit": {"type": "integer", "nullable": True, "description": "maximum results"},
                    },
                    "required": ["query", "mode", "color", "pair", "scores"],
                },
                "return": {"type": "array", "items": {"type": "string"}, "description": "search results"},
            },
        )

        class Search:
            """
            Search instance
            """

            def run(self, query: str) -> object:
                """
                Runs a search

                Args:
                    query: search query
                """

                return query

        # The receiver is skipped and a return type that doesn't convert is left out
        self.assertEqual(
            ToolSchema.create(Search().run)["parameters"],
            {"type": "object", "properties": {"query": {"type": "string", "description": "search query"}}, "required": ["query"]},
        )

        # pylint: disable=W0613
        def nodoc(query: str) -> str:
            return query

        def undescribed(query: str, limit: int) -> str:
            """
            Runs a search

            Args:
                query: search query
            """

            return query

        class Custom:
            """
            Custom class
            """

        def custom(query: Custom) -> str:
            """
            Runs a search

            Args:
                query: search query
            """

            return query

        def single(query: tuple[str]) -> str:
            """
            Runs a search

            Args:
                query: search query
            """

            return query

        for function, error in [(nodoc, DocstringError), (undescribed, DocstringError), (custom, TypeHintError), (single, TypeHintError)]:
            with self.subTest(function=function.__name__), self.assertRaises(error):
                ToolSchema.create(function)

        # Bare tuples are arrays and image and audio types are matched by name
        self.assertEqual(ToolSchema.hint(Tuple), {"type": "array"})
        self.assertEqual(ToolSchema.hint(torch.Tensor), {"type": "audio"})

        class Empty(Enum):
            """
            Enum without members
            """

        class Pair(Enum):
            """
            Enum with a value that isn't a JSON scalar
            """

            PAIR = (1, 2)

        for hint in [Literal[b"fast"], set[int], Empty, Pair]:
            with self.subTest(hint=hint), self.assertRaises(TypeHintError):
                ToolSchema.hint(hint)

    def testToolsWebSearch(self):
        """
        Test the web search tool parses search results
        """

        page = """
        <table>
          <tr><td><a class="result-link" href="#">txtai</a></td></tr>
          <tr><td class="result-snippet">All-in-one AI framework</td></tr>
          <tr><td><span class="link-text">github.com/neuml/txtai</span></td></tr>
          <tr><td><a class="result-link" href="#">txtai docs</a></td></tr>
          <tr><td><span class="link-text">neuml.github.io/txtai</span></td></tr>
        </table>
        """

        tool = ToolFactory.create({"tools": ["websearch"]})[0]
        self.assertIsInstance(tool, WebSearchTool)
        self.assertEqual(tool.name, "web_search")

        with patch.object(tool, "fetch", return_value=page.encode()) as fetch:
            self.assertEqual(
                tool("txtai framework"),
                "## Search Results\n\n[txtai](https://github.com/neuml/txtai)\nAll-in-one AI framework\n\n"
                "[txtai docs](https://neuml.github.io/txtai)\n",
            )
            fetch.assert_called_once_with("https://lite.duckduckgo.com/lite/?q=txtai+framework")

        with patch.object(tool, "fetch", return_value=b"<html></html>"), self.assertRaises(ValueError):
            tool("nothing")
