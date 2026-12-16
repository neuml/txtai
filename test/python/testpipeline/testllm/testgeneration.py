"""
Generation module tests
"""

import unittest

from txtai.pipeline.llm.generation import Generation


class TestGeneration(unittest.TestCase):
    """
    Generation tests.
    """

    def testEmptyBatch(self):
        """
        Test an empty input batch
        """

        generation = Generation()

        self.assertEqual(generation([], 8, False, None, "auto", True), [])
        self.assertEqual(list(generation([], 8, True, None, "auto", True)), [])
