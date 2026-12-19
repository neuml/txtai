"""
Streaming generation tests
"""

import unittest

from threading import Event
from unittest.mock import Mock

from txtai.pipeline.llm.huggingface import HFLLM


class TestStreaming(unittest.TestCase):
    """
    Tests the boundary between generation and the streaming iterator.
    """

    def model(self, generate):
        """Run the generation callback without loading weights."""
        model = HFLLM.__new__(HFLLM)
        model.pipeline = Mock(side_effect=generate)
        return model

    def testFailure(self):
        """Return the original exception, including any backend-specific details."""

        error = ValueError("invalid generation setting")
        model = self.model(error)
        with self.assertRaises(ValueError) as raised:
            list(model("question", stream=True))

        self.assertIs(raised.exception, error)

    def testFinalFailure(self):
        """A prompt can finish before the pipeline fails during postprocessing."""

        def generate(texts, streamer, **_):
            streamer.on_finalized_text(texts[0], stream_end=True)
            raise RuntimeError("postprocessing failed")

        chunks = iter(self.model(generate)("answer", stream=True))
        self.assertEqual(next(chunks), "answer")
        with self.assertRaisesRegex(RuntimeError, "postprocessing failed"):
            next(chunks)

    def testIncremental(self):
        """Deliver text while the pipeline is still generating the next prompt."""

        resume = Event()

        def generate(texts, streamer, **_):
            streamer.on_finalized_text(texts[0], stream_end=True)
            if not resume.wait(5):
                raise TimeoutError("consumer did not receive the first prompt")
            streamer.on_finalized_text("")
            streamer.on_finalized_text(texts[1], stream_end=True)

        chunks = iter(self.model(generate)(["one", "two"], stream=True))
        try:
            self.assertEqual(next(chunks), "one")
        finally:
            resume.set()

        self.assertEqual(list(chunks), ["", "two"])

    def testIndependentStreams(self):
        """An error belongs only to the request that produced it."""

        def generate(texts, streamer, **_):
            if texts[0] == "bad":
                raise ValueError("bad input")
            streamer.on_finalized_text(texts[0], stream_end=True)

        model = self.model(generate)
        failed = model("bad", stream=True)
        successful = model("good", stream=True)
        self.assertEqual(list(successful), ["good"])
        with self.assertRaisesRegex(ValueError, "bad input"):
            list(failed)

    def testPartialFailure(self):
        """Drain buffered text in order before raising a later prompt's error."""

        def generate(texts, streamer, **_):
            streamer.on_finalized_text(texts[0], stream_end=True)
            streamer.on_finalized_text("part")
            streamer.on_finalized_text(" two")
            raise LookupError(texts[1])

        chunks = iter(self.model(generate)(["first", "second", "third"], stream=True))
        self.assertEqual(next(chunks), "first")
        self.assertEqual(next(chunks), "part")
        self.assertEqual(next(chunks), " two")
        with self.assertRaisesRegex(LookupError, "second"):
            next(chunks)
