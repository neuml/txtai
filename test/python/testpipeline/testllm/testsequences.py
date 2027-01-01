"""
Sequences module tests
"""

import unittest

from txtai.pipeline import Sequences


class TestSequences(unittest.TestCase):
    """
    Sequences tests.
    """

    def testGeneration(self):
        """
        Test text2text pipeline generation
        """

        model = Sequences("t5-small")
        self.assertEqual(model("Testing the model", prefix="translate English to German: "), "Das Modell zu testen")

    def testGenerationBatch(self):
        """
        Test text2text pipeline generation with texts of different lengths
        """

        model = Sequences("t5-small")
        texts = ["Testing the model", "The house is wonderful and the garden is large"]
        prefix = "translate English to German: "

        # Results match running each text separately
        results = [model(text, prefix=prefix) for text in texts]
        self.assertEqual(model(texts, prefix=prefix), results)
        self.assertEqual(model(texts, prefix=prefix, batch_size=2), results)

        # Test streaming
        self.assertEqual("".join(model(texts, prefix=prefix, stream=True)), "".join(results))
