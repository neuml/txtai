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
        params = {"hnsw": {"efconstruction": 100, "m": 8, "randomseed": 0, "efsearch": 15}}

        def search(model, query, limit):
            """
            Search an index, retrying with a smaller limit on error.

            A search asking for every element in an index can raise a
            RuntimeError when rows have no path from the search entry point
            and are never visited - an upstream hnswlib issue
            (nmslib/hnswlib#608). Until it's fixed upstream, the standard
            procedure is to retry the search with a smaller limit, which
            returns the rows the graph can reach.
            """

            while True:
                try:
                    return model.search(query, limit)[0]
                except RuntimeError:
                    if limit <= 1:
                        raise

                    limit -= 1

        self.assertEqual(self.backend("hnsw", params).config["backend"], "hnsw")
        self.assertEqual(self.save("hnsw", params).count(), 10000)
        self.assertEqual(self.append("hnsw", params, 500).count(), 10500)
        self.assertEqual(self.delete("hnsw", params, [0, 1]).count(), 9998)
        self.assertEqual(self.delete("hnsw", params, [100000]).count(), 10000)
        self.assertGreater(self.search("hnsw", params), 0)

        # Run the limit search directly so it uses the retry above - a limit
        # above the row count asks for every element in the index
        model = self.backend("hnsw", params, 50)

        # Generate query vector
        query = np.random.rand(240).astype(np.float32)
        self.normalize(query)

        self.assertGreater(search(model, np.array([query]), 100)[0][1], 0)

        # Generate seeded test data - this configuration deterministically
        # has rows the graph search can't reach
        rng = np.random.RandomState(134)
        data = rng.rand(50, 240).astype(np.float32)
        self.normalize(data)

        query = rng.rand(1, 240).astype(np.float32)
        self.normalize(query)

        # Index with the custom settings
        ann = ANNFactory.create(
            {"backend": "hnsw", "dimensions": 240, "hnsw": {"m": 8, "efconstruction": 100, "randomseed": 0, "efsearch": 15}}
        )
        ann.index(data)

        # The search returns the reachable rows - with this configuration at
        # most a couple of rows are unreachable
        results = search(ann, query, 50)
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
