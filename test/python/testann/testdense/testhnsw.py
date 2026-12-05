"""
HNSW ANN module tests
"""

import os
import tempfile
from unittest.mock import Mock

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
        Test HNSW search retries with fewer results when it cannot reach the limit
        """

        # Generate seeded test data
        rng = np.random.RandomState(134)
        data = rng.rand(50, 240).astype(np.float32)
        self.normalize(data)

        query = rng.rand(1, 240).astype(np.float32)
        self.normalize(query)

        ann = ANNFactory.create({"backend": "hnsw", "dimensions": 240, "hnsw": {"m": 8, "efconstruction": 100, "randomseed": 0, "efsearch": 15}})
        ann.index(data)
        knn_query = ann.backend.knn_query

        def query_with_unreachable_results(queries, k):
            if k == 50:
                raise RuntimeError("Cannot return the results in a contiguous 2D array")
            return knn_query(queries, k=k)

        ann.backend = Mock(wraps=ann.backend)
        ann.backend.knn_query.side_effect = query_with_unreachable_results
        results = ann.search(query, 50)[0]

        self.assertEqual(len(results), 49)
        self.assertEqual(len({uid for uid, _ in results}), 49)

        # Results are sorted by score, highest first
        scores = [score for _, score in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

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
