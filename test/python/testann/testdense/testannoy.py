"""
Annoy ANN module tests
"""

import numpy as np

from .base import DenseTest


class TestAnnoy(DenseTest):
    """
    Annoy ANN tests.
    """

    def testAnnoy(self):
        """
        Test Annoy backend
        """

        self.runTests("annoy", None, False)

    def testAnnoyCustom(self):
        """
        Test Annoy backend with custom settings
        """

        # Test with custom settings
        self.runTests("annoy", {"annoy": {"ntrees": 2, "searchk": 1}}, False)

    def testAnnoyImplements(self):
        """
        Test that Annoy reports appends and deletes as not supported
        """

        model = self.backend("annoy")
        model.implements("search")

        for method in ["append", "delete"]:
            with self.assertRaisesRegex(NotImplementedError, f"{method} is not supported by the annoy backend"):
                model.implements(method)

    def testAnnoyNonPositiveLimit(self):
        """
        Test Annoy with zero and negative limits
        """

        model = self.backend("annoy", length=10)

        # Generate query vectors
        queries = np.random.rand(2, 240).astype(np.float32)
        self.normalize(queries)

        for limit in (0, -1):
            with self.subTest(limit=limit):
                self.assertEqual(model.search(queries[:1], limit), [[]])
                self.assertEqual(model.search(queries, limit), [[], []])

    def testAnnoySetsOffset(self):
        """
        Test that Annoy records the id offset on index, which Embeddings.exists requires
        """

        model = self.backend("annoy", length=10)
        self.assertEqual(model.config["offset"], 10)
