"""
LLM module tests
"""

import unittest

from unittest.mock import Mock, patch

import torch

from transformers import AutoModelForCausalLM, AutoTokenizer

from txtai.pipeline import LLM, Generation
from txtai.pipeline.llm.huggingface import StreamingResponse

# pylint: disable=C0411
from utils import Utils


class TestLLM(unittest.TestCase):
    """
    LLM tests.
    """

    def testArguments(self):
        """
        Test pipeline keyword arguments
        """

        start = "Hello, how are"

        # Test that text is generated with custom parameters
        model = LLM("hf-internal-testing/tiny-random-gpt2", task="language-generation", dtype="torch.float32")
        self.assertIsNotNone(model(start))

        model = LLM("hf-internal-testing/tiny-random-gpt2", task="language-generation", dtype=torch.float32)
        self.assertIsNotNone(model(start))

    def testBatchSize(self):
        """
        Test batch size
        """

        model = LLM("neuml/tiny-gpt2")
        self.assertIsNotNone(model(["Hello, how are"] * 2, batch_size=2))

    def testCustom(self):
        """
        Test custom LLM framework
        """

        model = LLM("hf-internal-testing/tiny-random-gpt2", task="language-generation", method="txtai.pipeline.HFGeneration")
        self.assertIsNotNone(model("Hello, how are"))

    def testCustomInvalid(self):
        """
        Test resolving an invalid LLM framework
        """

        with self.assertRaises(ImportError):
            LLM("hf-internal-testing/tiny-random-gpt2", method="pprint.pprint")

    def testCustomNotFound(self):
        """
        Test resolving an unresolvable LLM framework
        """

        with self.assertRaises(ImportError):
            LLM("hf-internal-testing/tiny-random-gpt2", method="notfound.generation")

    def testDefaultRole(self):
        """
        Test default role
        """

        model = LLM("hf-internal-testing/tiny-random-LlamaForCausalLM")
        generator = model.generator

        # Validate that the LLM supports chat messages
        self.assertEqual(model.ischat(), True)

        messages = [
            ("Hello", list),
            ("\n<|im_start|>Hello<|im_end|>", str),
            ("<|start|>Hello<|end|>", str),
            ("<|start_of_role|>system<|end_of_role|>", str),
            ("[INST]Hello[/INST]", str),
        ]

        for message, expected in messages:
            # Test auto detection of formats
            self.assertEqual(type(generator.format([message], "auto")[0]), expected)

            # Test always setting user chat messages
            self.assertEqual(type(generator.format([message], "user")[0]), list)

            # Test always keeping as prompt text
            self.assertEqual(type(generator.format([message], "prompt")[0]), str)

    def testDollarEquals(self):
        """
        Test that "$=" is kept in generated text
        """

        model = LLM("test", method="txtai.pipeline.Generation")

        for text in ["$x$=5", 'a[href$=".pdf"]', "Since $a$= $b$, a <= c"]:
            model.generator.execute = lambda *args, text=text, **kwargs: iter([text])

            # Output is the same with and without streaming
            self.assertEqual(model("question"), text)
            self.assertEqual(model(["question"]), [text])
            self.assertEqual("".join(model("question", stream=True)), text)

    def testDollarEqualsSequences(self):
        """
        Test that "$=" is transformed to "<=" with sequence to sequence models, which includes query translation models
        """

        text = "select text from txtai where entry $= date('now')"

        with (
            patch("txtai.pipeline.llm.huggingface.SequencesPipeline.load", return_value=(Mock(), Mock())),
            patch("txtai.pipeline.llm.huggingface.SequencesPipeline.generate", return_value=[text]),
        ):
            model = LLM("test", method="transformers", task="sequence-sequence")
            self.assertEqual(model("question"), text.replace("$=", "<="))

    def testEmptyBatch(self):
        """
        Test an empty input batch
        """

        generation = Generation()

        self.assertEqual(generation([], 8, False, None, "auto", True), [])
        self.assertEqual(list(generation([], 8, True, None, "auto", True)), [])

    def testEmptyChoices(self):
        """
        Test responses with empty or missing choices
        """

        generation = Generation()

        chunks = [
            {"choices": [{"delta": {"content": "Hello"}}]},
            {"choices": []},
            {"usage": {"total_tokens": 5}},
        ]
        self.assertEqual(list(generation.response(chunks)), ["Hello"])
        self.assertEqual(list(generation.response([{"choices": []}])), [""])

    def testEmptyStream(self):
        """Return no output when the upstream stream is empty."""
        model, _ = self.streammodel([])
        self.assertEqual(list(model("question", stream=True, stripthink=True)), [])

    def testExternal(self):
        """
        Test externally loaded model
        """

        model = AutoModelForCausalLM.from_pretrained("hf-internal-testing/tiny-random-gpt2")
        tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-gpt2")

        model = LLM((model, tokenizer), template="{text}")
        start = "Hello, how are"

        # Test that text is generated
        self.assertIsNotNone(model(start))

    def testMaxLength(self):
        """
        Test max length
        """

        model = LLM("neuml/tiny-gpt2")
        self.assertIsInstance(model("Hello, how are", maxlength=10), str)

    def testNotImplemented(self):
        """
        Test exceptions for non-implemented methods
        """

        generation = Generation()
        self.assertRaises(NotImplementedError, generation.stream, None, None, None, None)

    def testPartialThinkingPrefixes(self):
        """Handle split thinking prefixes, ordinary tags, and whitespace."""
        for chunks, expected in [
            (["<", "th", "ink>", "reason", "</think>", "answer"], "answer"),
            (["<", "table>", "answer"], "<table>answer"),
            (["  ", "plain", " answer"], "plain answer"),
            (["  ", "\n"], ""),
            (["<", "t"], "<t"),
            (["<|start|>assistant<|channel|>analysis<|message|>", "reason", "<|channel|>final<|message|>answer"], "answer"),
        ]:
            with self.subTest(chunks=chunks):
                model, _ = self.streammodel(chunks)
                self.assertEqual("".join(model("question", stream=True, stripthink=True)), expected)

    def testPlainAnswerIsIncremental(self):
        """Yield ordinary text before consuming subsequent chunks."""
        model, consumed = self.streammodel(["  blue", " sky"])
        result = model("question", stream=True, stripthink=True)
        self.assertEqual(next(result), "b")
        self.assertEqual(consumed, ["  blue"])
        self.assertEqual("".join(result), "lue sky")

    def testPromptText(self):
        """
        Test that prompt text is only removed from generated text for raw prompts
        """

        # pylint: disable=W0613
        def execute(texts, *args, **kwargs):
            return ["Hello! How can I help you today?" if isinstance(text, list) else f"{text} there" for text in texts]

        model = LLM("test", method="txtai.pipeline.Generation")
        model.generator.execute = execute

        # Chat messages aren't echoed back in generated text
        self.assertEqual(model("Hello"), "Hello! How can I help you today?")
        self.assertEqual(model(["Hello", "Hello"]), ["Hello! How can I help you today?"] * 2)

        # Raw prompts are echoed back in generated text
        self.assertEqual(model("Hello", defaultrole="prompt"), "there")

    def testPromptTextNotEchoed(self):
        """Keep prompt text inside a completion that does not echo the input."""

        model = LLM("test", method="txtai.pipeline.Generation")
        model.generator.execute = lambda texts, *args, **kwargs: [f"The answer is {text}." for text in texts]

        self.assertEqual(model("42", defaultrole="prompt"), "The answer is 42.")
        self.assertEqual(model(["42", "Paris"], defaultrole="prompt"), ["The answer is 42.", "The answer is Paris."])

    def testPromptTextRepeated(self):
        """
        Test that prompt text repeated by the model is kept in generated text for raw prompts
        """

        # pylint: disable=W0613
        def execute(texts, *args, **kwargs):
            return [f"{text} there. {text} again" for text in texts]

        model = LLM("test", method="txtai.pipeline.Generation")
        model.generator.execute = execute

        # Only the echoed raw prompt at the start of the generated text is removed
        self.assertEqual(model("Hello", defaultrole="prompt"), "there. Hello again")
        self.assertEqual(model(["Hello", "Bye"], defaultrole="prompt"), ["there. Hello again", "there. Bye again"])

    def testStop(self):
        """
        Test stop strings
        """

        model = LLM("neuml/tiny-gpt2")
        self.assertIsNotNone(model("Hello, how are", stop=["you"]))

        # Generation ends at the first stop string, with and without streaming
        self.assertEqual(model("Hello, how are", maxlength=20, do_sample=False, stop=["factors"]), "factors")
        self.assertEqual("".join(model("Hello, how are", maxlength=20, do_sample=False, stop=["factors"], stream=True)).strip(), "factors")

    def testStream(self):
        """
        Test streaming generation
        """

        model = LLM("neuml/tiny-gpt2")
        self.assertIsInstance(" ".join(x for x in model("Hello, how are", stream=True)), str)

        # Report the length error when the prompt reaches the generation limit.
        with self.assertRaisesRegex(ValueError, "max_length"):
            list(model("hello " * 512, stream=True))

    def testStreamEnd(self):
        """The final prompt ends the stream even if postprocessing is still pending."""
        response = StreamingResponse(Mock(side_effect=RuntimeError("postprocessing")), ["hello"], None)
        response.stream.on_finalized_text("answer", stream_end=True)
        self.assertEqual(list(response), ["answer"])

        # A later failure still belongs to the worker.
        with self.assertRaisesRegex(RuntimeError, "postprocessing"):
            response.thread.run()

    def testStreamSlow(self):
        """
        Test streaming generation waits for slow models
        """

        response = StreamingResponse(Mock(), ["hello"], None)
        self.assertEqual(response.stream.timeout, 300)

    def testStripThink(self):
        """
        Test stripthink parameter
        """

        # pylint: disable=W0613
        def execute1(*args, **kwargs):
            return ["<think>test</think>you"]

        def execute2(*args, **kwargs):
            return ["<|channel|>final<|message|> you"]

        model = LLM("hf-internal-testing/tiny-random-LlamaForCausalLM")

        for method in [execute1, execute2]:
            # Override execute method
            model.generator.execute = method
            self.assertEqual(model("Hello, how are", stripthink=True), "you")
            self.assertEqual(model("Hello, how are", stripthink=False), method()[0])

    def testStripthinkDisabled(self):
        """Preserve chunks and consume them on demand when stripping is disabled."""
        model, consumed = self.streammodel(["<think>reason</think>", "answer"])
        result = model("question", stream=True, stripthink=False)
        self.assertEqual(next(result), "<think>reason</think>")
        self.assertEqual(consumed, ["<think>reason</think>"])
        self.assertEqual(list(result), ["answer"])

    def testStripThinkPrompt(self):
        """
        Test stripthink parameter when the chat template adds the opening think tag to the prompt
        """

        # pylint: disable=W0613
        def execute(*args, **kwargs):
            return ["test</think>\n\nyou"]

        model = LLM("hf-internal-testing/tiny-random-LlamaForCausalLM")
        model.generator.execute = execute

        self.assertEqual(model("Hello, how are", stripthink=True), "you")
        self.assertEqual(model("Hello, how are", stripthink=False), execute()[0].strip())

    def testStripThinkStream(self):
        """
        Test stripthink parameter with streaming output
        """

        # pylint: disable=W0613
        def execute1(*args, **kwargs):
            yield from "<think>test</think>you"

        def execute2(*args, **kwargs):
            yield from "<|channel|>final<|message|>you"

        model = LLM("hf-internal-testing/tiny-random-LlamaForCausalLM")

        for method in [execute1, execute2]:
            # Override execute method
            model.generator.execute = method
            self.assertEqual("".join(model("Hello, how are", stripthink=True, stream=True)), "you")
            self.assertEqual("".join(model("Hello, how are", stripthink=False, stream=True)), "".join(list(method())))

    def testStripThinkStreamWhitespace(self):
        """Strip leading whitespace chunks emitted right after closing thinking tags."""
        for chunks, expected in [
            (["<think>", "reason", "</think>", "\n\n", "answer"], "answer"),
            (["<think>reason</think>", " answer", " more"], "answer more"),
            (["<think>reason</think>   ", "\n\n", "  answer"], "answer"),
            (["<think>reason</think>", "\n\n"], ""),
            (
                ["<|start|>assistant<|channel|>analysis<|message|>", "reason", "<|channel|>final<|message|>", "\n\n", "answer"],
                "answer",
            ),
        ]:
            with self.subTest(chunks=chunks):
                model, _ = self.streammodel(chunks)
                self.assertEqual("".join(model("question", stream=True, stripthink=True)), expected)

        # Streaming stays incremental once non-whitespace content arrives after thinking
        model, consumed = self.streammodel(["<think>reason</think>", "\n\n", "  answer", " more"])
        result = model("question", stream=True, stripthink=True)
        self.assertEqual(next(result), "a")
        self.assertEqual(consumed, ["<think>reason</think>", "\n\n", "  answer"])
        self.assertEqual("".join(result), "nswer more")

        # Reusable iterables are consumed once without repeating chunks
        self.assertEqual("".join(Generation().cleanstream(["<think>reason</think>", "\n\n", "answer"])), "answer")

    def testVision(self):
        """
        Test vision LLM
        """

        model = LLM("neuml/tiny-random-qwen2vl")
        result = model(
            [{"role": "user", "content": [{"type": "text", "text": "What is in this image?"}, {"type": "image", "image": Utils.PATH + "/books.jpg"}]}]
        )

        self.assertIsNotNone(result)

    def streammodel(self, chunks):
        """Create an LLM pipeline with a controlled upstream stream."""
        consumed = []

        def execute(*_args, **_kwargs):
            for chunk in chunks:
                consumed.append(chunk)
                yield chunk

        model = LLM("test", method="txtai.pipeline.Generation")
        model.generator.execute = execute
        return model, consumed
