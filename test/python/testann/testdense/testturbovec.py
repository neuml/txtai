"""
TurboVec ANN module tests
"""

import numpy as np

from .base import DenseTest


class TestTurboVec(DenseTest):
    """
    TurboVec ANN tests.
    """

    def testTurboVec(self):
        """
        Test turbovec backend
        """

        self.runTests("turbovec")

    def testTurboVecNonPositiveLimit(self):
        """
        Test TurboVec with zero and negative limits
        """

        # Generate query vectors
        queries = np.random.rand(2, 240).astype(np.float32)
        self.normalize(queries)

        model = self.backend("turbovec", length=100)

        for limit in (0, -1):
            with self.subTest(limit=limit):
                self.assertEqual(model.search(queries[:1], limit), [[]])
                self.assertEqual(model.search(queries, limit), [[], []])
