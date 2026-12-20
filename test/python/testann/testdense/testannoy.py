"""
Annoy ANN module tests
"""

import numpy as np

from txtai.ann import ANNFactory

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

        ann = ANNFactory.create({"backend": "annoy", "dimensions": 2})
        vectors = np.eye(2, dtype=np.float32)
        ann.index(vectors)

        self.assertEqual(ann.search(vectors, 1), [[(0, 1.0)], [(1, 1.0)]])
        for limit in (0, -1):
            with self.subTest(limit=limit):
                self.assertEqual(ann.search(vectors[:1], limit), [[]])
                self.assertEqual(ann.search(vectors, limit), [[], []])

    def testAnnoySetsOffset(self):
        """
        Test that Annoy records the id offset on index, which Embeddings.exists requires
        """

        model = self.backend("annoy", length=10)
        self.assertEqual(model.config["offset"], 10)
