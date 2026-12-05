"""
HNSW ANN module tests
"""

import os
import tempfile

import numpy as np

from txtai.ann import ANNFactory

from .base import DenseTest


class TestHNSW(DenseTest):
    """
    HNSW ANN tests.
    """

    def testHnsw(self):
        """
        Test Hnswlib backend
        """

        self.runTests("hnsw")

    def testHnswCustom(self):
        """
        Test Hnswlib backend with custom settings
        """

        # Test with custom settings
        self.runTests("hnsw", {"hnsw": {"efconstruction": 100, "m": 8, "randomseed": 0, "efsearch": 15}})

    def testHnswSearchAll(self):
        """
        Test HNSW search with a limit equal to the row count and an efsearch below the limit
        """

        # Generate seeded test data
        rng = np.random.RandomState(134)
        data = rng.rand(50, 240).astype(np.float32)
        self.normalize(data)

        query = rng.rand(1, 240).astype(np.float32)
        self.normalize(query)

        # Index with an efsearch value smaller than the number of rows
        ann = ANNFactory.create(
            {"backend": "hnsw", "dimensions": 240, "hnsw": {"m": 8, "efconstruction": 100, "randomseed": 0, "efsearch": 15}}
        )
        ann.index(data)

        # Requesting every indexed row should not raise. The graph search can't
        # always reach every row - rows with no path from the search entry point
        # are never visited - so the search returns the rows it can reach. With
        # this configuration at most a couple of rows are unreachable.
        results = ann.search(query, 50)[0]
        self.assertGreaterEqual(len(results), 48)
        self.assertLessEqual(len(results), 50)
        self.assertEqual(len({uid for uid, _ in results}), len(results))

        # Results are sorted by score, highest first
        scores = [score for _, score in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

        # A search below the row count is unchanged
        self.assertEqual(len(ann.search(query, 10)[0]), 10)

    def testHnswLoad(self):
        """
        Test Hnswlib backend with a configuration that doesn't have a delete counter
        """

        # Save an index
        index = os.path.join(tempfile.gettempdir(), "hnsw.load")
        self.backend("hnsw", length=100).save(index)

        # Open the index with a configuration that only has the settings needed to load it
        ann = ANNFactory.create({"backend": "hnsw", "dimensions": 240, "metric": "ip"})
        ann.load(index)

        # Validate count, search and delete
        self.assertEqual(ann.count(), 100)
        self.assertEqual(len(ann.search(np.random.rand(1, 240).astype(np.float32), 1)[0]), 1)

        ann.delete([0])
        self.assertEqual(ann.count(), 99)
