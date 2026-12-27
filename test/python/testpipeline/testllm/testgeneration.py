"""
Generation module tests
"""

import unittest

from txtai.pipeline.llm.generation import Generation


class TestGeneration(unittest.TestCase):
    """
    Generation tests.
    """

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
