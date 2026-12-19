"""
Quantized array search tests
"""

import unittest

from unittest.mock import patch

import numpy as np

from txtai.ann import ANNFactory


class TestHamming(unittest.TestCase):
    """
    Hamming search on packed vectors.
    """

    def testEmpty(self):
        """
        Preserve both axes when there are no queries or no indexed rows.
        """

        for backend in ("numpy", "torch"):
            ann = ANNFactory.create({"backend": backend, "dimensions": 4, "quantize": 1})
            self.addCleanup(ann.close)
            empty = np.empty((0, 4), dtype=np.uint8)
            data = np.ones((3, 4), dtype=np.uint8)
            ann.index(empty)
            self.assertEqual(ann.search(data, 1), [[], [], []])
            ann.index(data)
            self.assertEqual(ann.search(empty, 1), [])

    def testRanking(self):
        """
        Select top matches across blocks, preserving ties and filtering deleted rows.
        """

        rng = np.random.default_rng(17)
        data = rng.integers(256, size=(19, 8), dtype=np.uint8)
        data[-1] = data[0]
        queries = data[[0, 8, 18]].copy()

        for backend in ("numpy", "torch"):
            ann = ANNFactory.create({"backend": backend, "dimensions": 8, "quantize": 1})
            self.addCleanup(ann.close)
            ann.index(data[:14].copy())
            ann.append(data[14:].copy())
            ann.delete([8])

            for limit in (1, 5, 25):
                with self.subTest(backend=backend, limit=limit):
                    ann.hammingbatch = data.size * len(queries)
                    expected = ann.search(queries, limit)
                    ann.hammingbatch = 3 * 4 * data.shape[1]
                    results = ann.search(queries, limit)
                    self.assertEqual(results, expected)
                    if limit > len(data):
                        self.assertEqual(dict(results[1])[8], 0.0)
                        self.assertEqual(dict(results[0])[18], 1.0)

    def testScores(self):
        """
        Compare every score with the differing bits in the original packed bytes.
        """

        rng = np.random.default_rng(42)
        for backend in ("numpy", "torch"):
            for width in (1, 7, 48):
                with self.subTest(backend=backend, width=width):
                    data = rng.integers(256, size=(17, width), dtype=np.uint8)
                    queries = rng.integers(256, size=(11, width), dtype=np.uint8)
                    data[0], data[-1] = queries[-1], ~queries[-1]

                    ann = ANNFactory.create({"backend": backend, "dimensions": width, "quantize": 1})
                    self.addCleanup(ann.close)
                    ann.index(data)

                    bits = np.unpackbits(queries, axis=1)
                    expected = 1 - (bits[:, None] != np.unpackbits(data, axis=1)).mean(axis=2)
                    original = ann.numpy(ann.hammingscore(queries))
                    np.testing.assert_allclose(original, expected, atol=1e-7)

                    for budget in (width - 1, width * 5, width * 33, width * 34):
                        ann.hammingbatch = budget
                        np.testing.assert_array_equal(ann.numpy(ann.hammingscore(queries)), original)

    def testWorkspace(self):
        """
        Bound the broadcast even when a batch or a single query exceeds the block size.
        """

        for backend in ("numpy", "torch"):
            for queries, rows in [(1, 23), (3, 17), (13, 2)]:
                with self.subTest(backend=backend, queries=queries, rows=rows):
                    ann = ANNFactory.create({"backend": backend, "dimensions": 5, "quantize": 1})
                    self.addCleanup(ann.close)
                    ann.index(np.full((rows, 5), 255, dtype=np.uint8))

                    # Use a small workspace to exercise uneven blocks without allocating a large index.
                    ann.hammingbatch = 50
                    with patch.object(ann, "xor", wraps=ann.xor) as xor:
                        results = ann.search(np.full((queries, 5), 255, dtype=np.uint8), 1)

                    sizes = [np.prod(np.broadcast_shapes(left.shape, right.shape)) for (left, right), _ in xor.call_args_list]
                    self.assertLessEqual(max(sizes), ann.hammingbatch)
                    self.assertEqual(sum(sizes), queries * rows * 5)
                    self.assertEqual([row[0][1] for row in results], [1.0] * queries)
