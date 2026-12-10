"""Data module tests."""

import unittest

from txtai.data import Labels


class TestData(unittest.TestCase):
    """Data processing tests."""

    def testSparseIntegerClassIds(self):
        """Allocate an output position for the highest sparse integer ID."""
        labels = Labels(None, ("text", "label"), 16)
        result = labels.labels([{"text": "a", "label": 0}, {"text": "b", "label": 2}])
        self.assertEqual(result, 3, f"sparse class ids [0, 2] need 3 output classes, got {result}")
