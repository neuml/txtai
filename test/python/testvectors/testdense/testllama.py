"""
Llama module tests
"""

import os
import unittest
from unittest.mock import patch

import numpy as np

from txtai.vectors import VectorsFactory
from txtai.vectors.dense.llama import LlamaCpp


class TestLlamaCpp(unittest.TestCase):
    """
    llama.cpp vectors tests
    """

    @classmethod
    def setUpClass(cls):
        """
        Create LlamaCpp instance.
        """

        cls.model = VectorsFactory.create({"path": "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q2_K.gguf"}, None)

    def testIndex(self):
        """
        Test indexing with LlamaCpp vectors
        """

        ids, dimension, batches, stream = self.model.index([(0, "test", None)])

        self.assertEqual(len(ids), 1)
        self.assertEqual(dimension, 768)
        self.assertEqual(batches, 1)
        self.assertIsNotNone(os.path.exists(stream))

        # Test shape of serialized embeddings
        with open(stream, "rb") as queue:
            self.assertEqual(np.load(queue).shape, (1, 768))

    def testLongText(self):
        """
        Test long texts are not truncated to a small number of tokens
        """

        prefix = " ".join(f"word{x}" for x in range(150))
        embeddings = self.model.encode([f"{prefix} apples and oranges", f"{prefix} cars and trucks"])

        self.assertFalse(np.allclose(embeddings[0], embeddings[1]))


class TestLlamaCppConfig(unittest.TestCase):
    """
    llama.cpp vectors configuration tests
    """

    @patch("txtai.vectors.dense.llama.llama", create=True)
    @patch("txtai.vectors.dense.llama.LLAMA_CPP", True)
    def testConfigNotModified(self, llama):
        """
        Test the embeddings configuration isn't updated with llama.cpp default parameters
        """

        config = {"path": __file__, "maxlength": 512, "vectors": {"n_batch": 256}}
        LlamaCpp(config, None, None)

        # Defaults are passed to llama.cpp
        _, kwargs = llama.Llama.call_args
        self.assertEqual(kwargs["n_batch"], 256)
        self.assertEqual(kwargs["n_ctx"], 512)
        self.assertIn("n_gpu_layers", kwargs)
        self.assertFalse(kwargs["verbose"])

        # Defaults are not persisted to the configuration
        self.assertEqual(config["vectors"], {"n_batch": 256})
