"""
RaBitQ ANN module tests
"""

import os
import tempfile
import time

from unittest.mock import Mock, patch

import numpy as np

from rabitqlib import HnswIndex, IvfIndex

from txtai.ann import ANNFactory

from .base import DenseTest


class TestRaBitQ(DenseTest):
    """
    RaBitQ ANN tests.
    """

    def testRabitQ(self):
        """
        Test RaBitQ backend
        """

        self.runTests("rabitq")

    def testRabitQAppendDelete(self):
        """
        Test RaBitQ ivf appends and deletes rows without retaining vectors
        """

        # Generate dummy data
        data = np.random.rand(100, 240).astype(np.float32)
        self.normalize(data)

        # Raw vectors rank exactly, ivf probes every cluster
        config = {"backend": "rabitq", "dimensions": 240, "rabitq": {"nbits": 32, "nprobe": 100}}
        ann = ANNFactory.create(config)
        ann.index(data)

        # Appended rows continue the ids
        ann.append(data[:10])
        self.assertEqual(ann.count(), 110)
        self.assertEqual(ann.config["offset"], 110)
        self.assertEqual({uid for uid, _ in ann.search(data[5:6], 2)[0]}, {5, 105})

        # Unknown and repeated ids are ignored, deleted rows are skipped by search and the limit is still filled
        ann.delete([5, 5, 1000, -1])
        self.assertEqual(ann.count(), 109)
        for result in ann.search(data[:20], 10):
            self.assertEqual(len(result), 10)
            self.assertNotIn(5, {uid for uid, _ in result})

        # Deletes are kept in a new instance created from the saved config, like Embeddings.load
        index = os.path.join(tempfile.gettempdir(), f"rabitq.delete.{round(time.time() * 1000)}")
        ann.save(index)
        loaded = ANNFactory.create(dict(ann.config))
        loaded.load(index)
        self.assertEqual(loaded.count(), 109)
        self.assertEqual(loaded.search(data[:3], 5), ann.search(data[:3], 5))

        # A deleted row stays hidden after a reload, even for a query equal to its vector
        self.assertNotIn(5, {uid for uid, _ in loaded.search(data[5:6], 10)[0]})

        # Appends and deletes continue after a reload
        loaded.append(data[:5])
        self.assertEqual(loaded.count(), 114)
        loaded.delete([0])
        self.assertEqual(loaded.count(), 113)

        # Deleting every row leaves an empty index
        loaded.delete(list(range(200)))
        self.assertEqual(loaded.count(), 0)
        self.assertEqual(loaded.search(data[:1], 10), [[]])

    def testRabitQCustom(self):
        """
        Test RaBitQ backend with custom settings
        """

        # Test with custom settings
        self.runTests("rabitq", {"rabitq": {"mode": "hnsw"}})
        self.runTests("rabitq", {"rabitq": {"clusters": 8, "nprobe": 2}}, False)
        self.runTests("rabitq", {"rabitq": {"nbits": 4}}, False)
        self.runTests("rabitq", {"rabitq": {"mode": "hnsw", "nbits": 4}}, False)
        self.runTests("rabitq", {"rabitq": {"nbits": 32}})

        # Generate dummy data
        data = np.random.rand(100, 240).astype(np.float32)
        self.normalize(data)

        # Test invalid modes and quantization bits
        for mode, nbits in [("invalid", 1), ("ivf", 10), ("hnsw", 32)]:
            with self.assertRaises(ValueError):
                ann = ANNFactory.create({"backend": "rabitq", "dimensions": 240, "rabitq": {"mode": mode, "nbits": nbits}})
                ann.index(data)

        # Test a failed load leaves an empty index
        ann = ANNFactory.create({"backend": "rabitq", "dimensions": 240})
        ann.index(data)
        index = os.path.join(tempfile.gettempdir(), f"rabitq.invalid.{round(time.time() * 1000)}")
        ann.save(index)
        ann.config["rabitq"] = {"mode": "invalid"}
        with self.assertRaises(ValueError):
            ann.load(index)
        self.assertEqual(ann.count(), 0)

    def testRabitQHnswAppendDelete(self):
        """
        Test RaBitQ hnsw appends and deletes rows
        """

        ann, data = self.hnsw()

        # Appended rows continue the ids
        ann.append(data[100:110])
        self.assertEqual(ann.count(), 110)
        self.assertEqual(ann.config["offset"], 110)
        self.assertEqual(ann.search(data[105:106], 1)[0][0][0], 105)

        # Scores are inner products
        self.assertAlmostEqual(ann.search(data[5:6], 1)[0][0][1], 1.0, places=2)

        # Empty updates keep the count and offset
        ann.append(data[:0])
        ann.delete([])
        self.assertEqual(ann.count(), 110)
        self.assertEqual(ann.config["offset"], 110)

        # Unknown, negative and repeated ids are ignored
        ann.delete([5, 5, 1000, -1])
        ann.delete([5])
        self.assertEqual(ann.count(), 109)

        # Searches skip the deleted row and fill the limit on this data
        for result in ann.search(data[:20], 10):
            self.assertEqual(len(result), 10)
            self.assertNotIn(5, {uid for uid, _ in result})

        # Nonpositive limits are empty with deleted rows
        for limit in (0, -1):
            self.assertEqual(ann.search(data[:2], limit), [[], []])

    def testRabitQHnswDeleteAll(self):
        """
        Test RaBitQ hnsw appends after the indexed rows are deleted
        """

        ann, data = self.hnsw()

        # Deleting the indexed rows leaves an empty index
        ann.delete(list(range(100)))
        self.assertEqual(ann.count(), 0)
        self.assertEqual(ann.search(data[:2], 10), [[], []])

        # An empty index can be reloaded
        for model in (ann, self.reload(ann)):
            self.assertEqual(model.count(), 0)
            self.assertEqual(model.search(data[:2], 10), [[], []])

            # Appended rows don't reuse the ids of deleted rows
            model.append(data[100:])
            self.assertEqual(model.count(), 20)
            self.assertEqual(model.config["offset"], 120)
            for x, result in enumerate(model.search(data[100:], 50)):
                self.assertEqual({uid for uid, _ in result}, set(range(100, 120)))
                self.assertEqual(result[0][0], 100 + x)

    def testRabitQHnswEfsearch(self):
        """
        Test RaBitQ hnsw search breadth is scaled with deleted rows
        """

        # Stored rows, live rows, limit, efsearch and expected breadth
        for stored, live, limit, efsearch, expected in [
            (100, 30, 10, 15, 50),
            (100, 30, 20, 15, 67),
            (200, 90, 10, None, 143),
            (200, 90, 70, None, 156),
            # Clamped to the stored rows
            (100, 30, 10, None, 100),
            (100, 30, 70, None, 100),
            (200, 90, 10, 2**63, 200),
        ]:
            with self.subTest(stored=stored, live=live, limit=limit, efsearch=efsearch):
                ann, data = self.hnsw({"efsearch": efsearch} if efsearch else {}, stored)

                # Configured value is unchanged without deleted rows
                self.assertEqual(self.breadth(ann, data[:1], limit), efsearch)

                # Breadth is scaled by stored rows / live rows and kept after a reload
                ann.delete(list(range(stored - live)))
                for model in (ann, self.reload(ann)):
                    self.assertEqual(self.breadth(model, data[:1], limit), expected)

        # With 10 of 100 rows live, breadths of 10 and 2**63 both end at the stored row count and return the 10 live rows
        for efsearch in (10, 2**63):
            ann, data = self.hnsw({"efsearch": efsearch})
            ann.delete(list(range(90)))
            for model in (ann, self.reload(ann)):
                for result in model.search(data[:20], 10):
                    self.assertEqual({uid for uid, _ in result}, set(range(90, 100)))

        # A value too large for a float is clamped to the stored rows with deleted rows
        ann, data = self.hnsw({"efsearch": 2**1024})
        self.assertEqual(ann.efsearch(10), 2**1024)
        ann.delete(list(range(70)))
        self.assertEqual(self.breadth(ann, data[:1], 10), 100)

        # Nonpositive values are passed through unchanged, with and without deleted rows
        for efsearch in (0, -1):
            ann, _ = self.hnsw({"efsearch": efsearch})
            self.assertEqual(ann.efsearch(10), efsearch)
            ann.delete(list(range(70)))
            self.assertEqual(ann.efsearch(10), efsearch)

        # Configured value is unchanged without live rows
        for efsearch in (None, 15):
            ann, _ = self.hnsw({"efsearch": efsearch})
            ann.delete(list(range(100)))
            self.assertEqual(ann.efsearch(10), efsearch)

    def testRabitQHnswReload(self):
        """
        Test RaBitQ hnsw deletes, saves, loads and then appends
        """

        ann, data = self.hnsw()
        ann.delete([5, 6])

        # Deletes are kept after a reload, even for a query equal to a deleted vector
        loaded = self.reload(ann)
        self.assertEqual(loaded.count(), 98)
        self.assertEqual(loaded.search(data[:10], 10), ann.search(data[:10], 10))
        self.assertNotIn(5, {uid for uid, _ in loaded.search(data[5:6], 98)[0]})

        # Appended rows continue from the last stored row
        loaded.append(data[100:102])
        self.assertEqual(loaded.count(), 100)
        self.assertEqual(loaded.config["offset"], 102)
        self.assertEqual([result[0][0] for result in loaded.search(data[100:102], 1)], [100, 101])

        # Appended rows can be deleted, searches skip them and fill the limit on this data
        loaded.delete([100])
        self.assertEqual(loaded.count(), 99)
        for result in loaded.search(data[:10], 10):
            self.assertEqual(len(result), 10)
            self.assertFalse({5, 6, 100} & {uid for uid, _ in result})

    def testRabitQNativeCounts(self):
        """
        Test native counts after loading deleted rows and spare HNSW capacity
        """

        data = np.random.default_rng(0).random((8, 64), dtype=np.float32)
        self.normalize(data)
        centroids = data.mean(axis=0, keepdims=True)
        clusterids = np.zeros(len(data), dtype=np.uint32)

        for mode in ["ivf", "hnsw"]:
            if mode == "ivf":
                native = IvfIndex(64, 1, nbits=4, metric="ip")
            else:
                # Spare capacity beyond the stored rows
                native = HnswIndex(64, nbits=4, num_clusters=1, metric="ip")
                native.reserve(16)

            native.set_centroids(centroids)
            native.add(data, cluster_ids=clusterids)
            native.remove(np.array([0], dtype=np.int64))

            with tempfile.TemporaryDirectory() as directory:
                path = os.path.join(directory, "index")
                native.save(path)

                # Old saved configs may still have a deletes counter; native counts already exclude it.
                for metadata in [{}, {"deletes": 1}]:
                    with self.subTest(mode=mode, metadata=metadata):
                        config = {"backend": "rabitq", "dimensions": 64, "rabitq": {"mode": mode, "nprobe": 1}, **metadata}
                        ann = ANNFactory.create(config)
                        self.assertEqual(ann.count(), 0)
                        ann.load(path)
                        self.assertEqual(ann.count(), 7)
                        self.assertEqual(ann.backend.num_stored_points, 8)

                        # Deleted slots keep their IDs; appended IDs continue from num_stored_points.
                        ann.append(data[:1])
                        self.assertEqual(ann.config["offset"], 9)
                        self.assertEqual(ann.count(), 8)
                        ann.delete([8, 8, 9, -1])
                        self.assertEqual(ann.count(), 7)
                        ann.delete(list(range(9)))
                        self.assertEqual(ann.count(), 0)
                        self.assertEqual(ann.search(data[:1], 10), [[]])

    def testRabitQNonPositiveLimit(self):
        """
        Test RaBitQ with zero and negative limits
        """

        # Generate query vectors
        queries = np.random.rand(2, 240).astype(np.float32)
        self.normalize(queries)

        for mode in ["ivf", "hnsw"]:
            model = self.backend("rabitq", {"rabitq": {"mode": mode}}, length=100)

            for limit in (0, -1):
                with self.subTest(mode=mode, limit=limit):
                    self.assertEqual(model.search(queries[:1], limit), [[]])
                    self.assertEqual(model.search(queries, limit), [[], []])

    def testRabitQUnfilled(self):
        """
        Test unfilled result slots are dropped
        """

        # Generate dummy data
        data = np.random.rand(500, 240).astype(np.float32)
        self.normalize(data)

        # Probing one of ten clusters leaves part of each result list unfilled
        ann = ANNFactory.create({"backend": "rabitq", "dimensions": 240, "rabitq": {"clusters": 10, "nprobe": 1}})
        ann.index(data)

        results = ann.search(data[:5], data.shape[0])
        for result in results:
            self.assertLess(len(result), data.shape[0])
            self.assertTrue(all(uid >= 0 and np.isfinite(score) for uid, score in result))

    def testRabitQUpdate(self):
        """
        Test RaBitQ stores a single file
        """

        # Generate dummy data
        data = np.random.rand(100, 240).astype(np.float32)
        self.normalize(data)

        for mode in ["ivf", "hnsw"]:
            ann = ANNFactory.create({"backend": "rabitq", "dimensions": 240, "rabitq": {"mode": mode, "nprobe": 100}})
            ann.index(data)

            # Offset marks the index as existing, see Embeddings.exists
            self.assertEqual(ann.config["offset"], 100)

            # Limit above the row count returns every row
            for result in ann.search(data[:2], 200):
                self.assertEqual(len(result), 100)

            # Index is a single file that reloads with the same count and results
            index = os.path.join(tempfile.gettempdir(), f"rabitq.{mode}.{round(time.time() * 1000)}")
            ann.save(index)
            self.assertTrue(os.path.isfile(index))

            # File is the native index, readable without the wrapper
            native = IvfIndex.load(index) if mode == "ivf" else HnswIndex.load(index)
            self.assertEqual(native.num_stored_points, 100)

            expected = ann.search(data[:2], 10)
            ann.load(index)
            self.assertEqual(ann.count(), 100)
            self.assertEqual(ann.search(data[:2], 10), expected)

    def breadth(self, ann, queries, limit):
        """
        Runs a search and returns the search breadth passed to the native index.

        Args:
            ann: ANN model
            queries: queries array
            limit: maximum results

        Returns:
            native search breadth
        """

        native = ann.backend
        backend = Mock(wraps=native, num_points=native.num_points, num_stored_points=native.num_stored_points)
        with patch.object(ann, "backend", backend):
            ann.search(queries, limit)

        return backend.search.call_args.args[2]

    def hnsw(self, settings=None, rows=100):
        """
        Builds a hnsw index.

        Args:
            settings: additional rabitq settings
            rows: number of rows

        Returns:
            (ANN model, indexed data followed by 20 rows that are not indexed)
        """

        data = np.random.default_rng(0).normal(size=(rows + 20, 240)).astype(np.float32)
        self.normalize(data)

        # Uses 9 bits, the most that hnsw supports, so that rows rank first for their own vector on this data
        ann = ANNFactory.create({"backend": "rabitq", "dimensions": 240, "rabitq": {"mode": "hnsw", "nbits": 9, **(settings or {})}})
        ann.index(data[:rows])

        return ann, data

    def reload(self, ann):
        """
        Saves an index and loads it in a new instance created from the saved config, like Embeddings.load.

        Args:
            ann: ANN model

        Returns:
            new ANN model
        """

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "index")
            ann.save(path)

            loaded = ANNFactory.create(dict(ann.config))
            loaded.load(path)

        return loaded
