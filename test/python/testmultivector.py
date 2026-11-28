"""
Multi-vector module tests
"""

import gc
import os
import tempfile
import unittest
import weakref

from unittest.mock import patch

import numpy as np
import torch

from txtai.embeddings import Embeddings
from txtai.multivector import MultiVector, MultiVectorFactory, NumPy
from txtai.pipeline import LateEncoder


class TestMultiVector(unittest.TestCase):
    """
    Multi-vector tests.
    """

    @classmethod
    def setUpClass(cls):
        """
        Initialize test data.
        """

        cls.data = [
            "US tops 5 million confirmed virus cases",
            "Canada's last fully intact ice shelf has suddenly collapsed, forming a Manhattan-sized iceberg",
            "Beijing mobilises invasion craft along coast as Taiwan tensions escalate",
            "The National Park Service warns against sacrificing slower friends in a bear attack",
            "Maine man wins $1M from $25 lottery ticket",
            "Make huge profits without work, earn up to $100,000 a day",
        ]

    def testFactoryCustom(self):
        """
        Test resolving a custom multi-vector backend
        """

        config = {"backend": "txtai.multivector.NumPy", "path": "neuml/colbert-bert-tiny", "gpu": False}
        with Embeddings(keyword=True, multivector=config) as embeddings:
            embeddings.index(self.data[:2])
            self.assertIsInstance(embeddings.multivector, NumPy)
            self.assertEqual(embeddings.config["multivector"]["backend"], "txtai.multivector.NumPy")
            self.assertEqual(embeddings.multivector.search("ice shelf")[0][0], 1)

    def testFactoryDefault(self):
        """
        Test the default multi-vector backend and stored configuration
        """

        with self.multivector() as embeddings:
            embeddings.index(self.data[:1])
            self.assertIsInstance(embeddings.multivector, NumPy)
            self.assertEqual(embeddings.config["multivector"]["backend"], "numpy")
            self.assertEqual(embeddings.multivector.search("virus cases")[0][0], "0")

    def testFactoryUnresolvable(self):
        """
        Test resolving an unresolvable multi-vector backend
        """

        with self.assertRaisesRegex(ImportError, "Unable to resolve multivector backend: 'notfound.multivector'"):
            MultiVectorFactory.create(None, {"backend": "notfound.multivector"})

    def testMultiVectorArchive(self):
        """
        Test saving and loading a multi-vector index archive
        """

        # Index data without content
        with tempfile.TemporaryDirectory() as directory, self.multivector(False) as embeddings:
            embeddings.index(self.data[:2])
            original = embeddings.multivector.score("virus cases", [0, 1])

            # Save to an archive, load it and check the scores are unchanged
            archive = os.path.join(directory, "index.tar.gz")
            embeddings.save(archive)
            embeddings.load(archive)
            self.assertEqual(embeddings.multivector.score("virus cases", [0, 1]), original)
            self.assertEqual(len(embeddings.multivector.offsets), 3)

    def testMultiVectorClose(self):
        """
        Test close releases multi-vector arrays and references
        """

        # Index data and close the index
        embeddings = self.multivector()
        embeddings.index(self.data[:1])
        store = embeddings.multivector
        embeddings.close()

        # Every array and reference is released
        self.assertIsNone(embeddings.multivector)
        self.assertIsNone(store.encoder)
        self.assertIsNone(store.embeddings)
        self.assertIsNone(store.tokens)
        self.assertIsNone(store.scales)
        self.assertIsNone(store.offsets)

    def testMultiVectorCloud(self):
        """
        Test saving and loading a multi-vector index with cloud storage
        """

        with tempfile.TemporaryDirectory() as directory, self.multivector() as embeddings:
            # Index data and generate scores
            embeddings.index(self.data[:2])
            original = embeddings.multivector.score("virus cases", ["0", "1"])

            # Save and load through a mock cloud provider
            with patch("txtai.embeddings.base.CloudFactory.create") as create:
                cloud = create.return_value
                cloud.load.return_value = directory
                embeddings.save(directory, cloud={"provider": "mock"})
                cloud.save.assert_called_once_with(directory)
                self.assertTrue(os.path.isfile(os.path.join(directory, "multivector")))
                embeddings.load("remote-index", cloud={"provider": "mock"})
                cloud.load.assert_called_once_with("remote-index")

            # Scores and rows are unchanged
            self.assertEqual(embeddings.multivector.score("virus cases", ["0", "1"]), original)
            self.assertEqual(len(embeddings.multivector.offsets), 3)

    def testMultiVectorDefaultOff(self):
        """
        Test multi-vector is off by default and adds no file
        """

        with tempfile.TemporaryDirectory() as directory:
            with Embeddings(keyword=True, content=True) as embeddings:
                # No multi-vector index before or after indexing
                self.assertIsNone(embeddings.multivector)
                embeddings.index(self.data[:2])
                self.assertIsNone(embeddings.multivector)

                # Save and load writes the original file list
                embeddings.save(directory)
                self.assertEqual(sorted(os.listdir(directory)), ["config.json", "documents", "scoring", "scoring.terms"])
                embeddings.load(directory)
                self.assertIsNone(embeddings.multivector)

    def testMultiVectorDelete(self):
        """
        Test multi-vector delete keeps remaining scores and empty slots
        """

        for content in [True, False]:
            with self.multivector(content) as embeddings:
                # Index data and generate scores
                embeddings.index(self.data)
                store = embeddings.multivector
                ids = [str(x) if content else x for x in range(len(self.data))]
                before = dict(store.score("lottery ticket", ids))

                # First, last, adjacent, duplicate and out-of-order internal ids
                store.delete([5, 2, 0, 3, 2])
                # Repeated deletes of already-empty slots must preserve surviving rows
                store.delete([2, 0, 5])
                remaining = store.score("lottery ticket", ids)
                self.assertEqual({uid for uid, _ in remaining}, {ids[1], ids[4]})
                for uid, score in remaining:
                    self.assertAlmostEqual(score, before[uid], places=6)
                self.assertEqual(len(store.offsets), len(self.data) + 1)
                self.assertEqual(np.diff(store.offsets)[[0, 2, 3, 5]].tolist(), [0, 0, 0, 0])

                # The Embeddings delete hook resolves external ids before compaction
                embeddings.delete([ids[1]])
                remaining = store.score("lottery ticket", ids)
                self.assertEqual([uid for uid, _ in remaining], [ids[4]])
                self.assertAlmostEqual(remaining[0][1], before[ids[4]], places=6)

    def testMultiVectorDisabled(self):
        """
        Test falsy configuration disables multi-vector indexing and saving
        """

        # Each falsy value disables multi-vector indexing and the saved file
        for config in [False, None, 0]:
            with tempfile.TemporaryDirectory() as directory, Embeddings(keyword=True, content=True, multivector=config) as embeddings:
                embeddings.index(self.data[:2])
                self.assertIsNone(embeddings.multivector)
                embeddings.save(directory)
                self.assertFalse(os.path.exists(os.path.join(directory, "multivector")))
                embeddings.load(directory)
                self.assertIsNone(embeddings.multivector)

    def testMultiVectorDtype(self):
        """
        Test candidate tensors match the query dtype and device
        """

        with self.multivector() as embeddings:
            # Index data and encode a float64 query
            embeddings.index(self.data[:2])
            store = embeddings.multivector
            query = store.encoder.encode(["virus cases"], "query").to(dtype=torch.float64, device="cpu")

            # Candidates are converted to the query dtype and device
            with patch.object(store.encoder, "encode", return_value=query), patch.object(store.encoder, "score", wraps=store.encoder.score) as score:
                result = store.score("virus cases", ["0", "1"])
                self.assertEqual(len(result), 2)
                queries, data, _ = score.call_args.args
                self.assertEqual(data.dtype, queries.dtype)
                self.assertEqual(data.device, queries.device)
                self.assertEqual(data.dtype, torch.float64)
                self.assertEqual(data.device.type, "cpu")

    def testMultiVectorIndex(self):
        """
        Test multi-vector scoring of only the supplied search ids
        """

        for content in [True, False]:
            with self.multivector(content) as embeddings:
                # Index data and search
                embeddings.index(self.data)
                store = embeddings.multivector
                results = embeddings.search("lottery ticket", 3)
                ids = [row["id"] if content else row[0] for row in results]

                # Score the search ids with one encoder call
                with patch.object(store.encoder, "score", wraps=store.encoder.score) as score:
                    ranked = store.score("lottery ticket", ids)
                    self.assertEqual(score.call_count, 1)
                self.assertEqual({uid for uid, _ in ranked}, set(ids))
                self.assertEqual(ranked[0][0], "4" if content else 4)
                self.assertEqual(ranked, sorted(ranked, key=lambda row: -row[1]))

                # Limits, empty and unknown ids
                self.assertEqual(store.score("lottery ticket", ids, 1), ranked[:1])
                self.assertEqual(store.score("lottery ticket", []), [])
                self.assertEqual(store.score("lottery ticket", ["unknown"]), [])
                self.assertEqual(len(store.offsets), len(self.data) + 1)

    def testMultiVectorNoneText(self):
        """
        Test metadata without text consumes no index id
        """

        with self.multivector(batch=2, columns={"text": "value"}) as embeddings:
            # Index a metadata row with no text between two text rows
            embeddings.index([("a", {"value": self.data[0]}), ("metadata", {"value": None}), ("b", {"value": self.data[4]})])
            store = embeddings.multivector
            self.assertEqual(len(store.offsets), 3)
            self.assertEqual(embeddings.database.ids(["a", "b"]), [(0, "a"), (1, "b")])
            self.assertEqual(store.score("lottery ticket", ["a", "b"])[0][0], "b")

            # Delete the metadata row and a text row
            embeddings.delete(["metadata", "a"])
            self.assertEqual(store.offsets[0], store.offsets[1])
            self.assertEqual([uid for uid, _ in store.score("lottery ticket", ["a", "b"])], ["b"])

    def testMultiVectorObjects(self):
        """
        Test non-text objects get empty multi-vector rows
        """

        def transform(data):
            return np.array([[len(value), 1] for value in data], dtype=np.float32)

        # Index metadata, an object and tokens with an external transform
        with Embeddings(
            method="external",
            transform=transform,
            backend="numpy",
            content=True,
            batch=1,
            multivector={"path": "neuml/colbert-bert-tiny", "gpu": False},
        ) as embeddings:
            embeddings.index([("meta", {"label": "x"}), ("object", {"object": b"bytes"}), ("text", ["lottery", "ticket"])])
            store = embeddings.multivector
            self.assertEqual(store.offsets.dtype, np.int64)
            self.assertEqual(store.offsets[:2].tolist(), [0, 0])
            self.assertEqual(len(store.offsets), 3)
            self.assertEqual(store.score("lottery", ["object"]), [])
            self.assertEqual(store.score("lottery", ["object", "text"])[0][0], "text")

            # Reindex an object only
            embeddings.index([("object", {"object": b"bytes"})])
            self.assertEqual(embeddings.multivector.offsets.tolist(), [0, 0])
            self.assertEqual(embeddings.multivector.score("lottery", ["object"]), [])

    def testMultiVectorOwnership(self):
        """
        Test upsert only writes to arrays the store allocated
        """

        with self.multivector() as embeddings:
            # Index data and upsert twice, the second upsert reuses earlier rows in place
            embeddings.index([(str(x), text) for x, text in enumerate(self.data)])
            embeddings.upsert([("new1", self.data[0])])
            store = embeddings.multivector
            before = store.tokens
            embeddings.upsert([("new2", self.data[1])])
            self.assertTrue(np.shares_memory(before, store.tokens))

            # Assign a view of a larger outside array
            rows = len(store.tokens)
            outside = np.full((2 * rows + 64, store.tokens.shape[1]), 5, dtype=np.int8)
            outside[:rows] = -store.tokens
            store.tokens = outside[:rows]
            expected = outside.copy()

            # Upsert keeps the assigned rows and never writes to or shares the outside array
            embeddings.upsert([("new3", self.data[2])])
            np.testing.assert_array_equal(outside, expected)
            np.testing.assert_array_equal(store.tokens[:rows], expected[:rows])
            self.assertEqual(len(store.tokens), store.offsets[-1])
            self.assertFalse(np.shares_memory(store.tokens, outside))

            # Upsert rejects stored tokens with a different width
            store.tokens = np.zeros((len(store.tokens), 1), dtype=np.int8)
            with self.assertRaises(ValueError):
                embeddings.upsert([("new4", self.data[3])])

    def testMultiVectorReindex(self):
        """
        Test reindex rebuilds or disables multi-vector rows
        """

        with self.multivector() as embeddings:
            # Index data, delete a row and reindex
            embeddings.index([("a", self.data[0]), ("b", self.data[4])])
            embeddings.delete(["a"])
            previous = embeddings.multivector
            config = embeddings.config.copy()
            embeddings.reindex(config)
            self.assertIsNone(previous.encoder)
            self.assertEqual(len(embeddings.multivector.offsets), 2)
            self.assertEqual(embeddings.database.ids(["b"]), [(0, "b")])
            self.assertEqual(embeddings.multivector.score("lottery ticket", ["a", "b"])[0][0], "b")

            # Reindex without the multi-vector configuration
            config.pop("multivector")
            embeddings.reindex(config)
            self.assertIsNone(embeddings.multivector)

    def testMultiVectorRelease(self):
        """
        Test delete and load release replaced multi-vector arrays
        """

        with tempfile.TemporaryDirectory() as directory, self.multivector() as embeddings:
            # Index data and keep references to the stored arrays
            embeddings.index([(str(x), text) for x, text in enumerate(self.data)])
            store = embeddings.multivector
            offsets = store.offsets
            expected = offsets.copy()
            tokens, scales = weakref.ref(store.tokens), weakref.ref(store.scales)

            # Delete keeps the earlier offsets and releases the replaced arrays
            embeddings.delete(["1"])
            gc.collect()
            np.testing.assert_array_equal(offsets, expected)
            self.assertIsNone(tokens())
            self.assertIsNone(scales())

            # Load releases the replaced arrays
            embeddings.upsert([("new1", self.data[1])])
            embeddings.save(directory)
            tokens, scales = weakref.ref(store.tokens), weakref.ref(store.scales)
            store.load(os.path.join(directory, "multivector"))
            gc.collect()
            self.assertIsNone(tokens())
            self.assertIsNone(scales())

    def testMultiVectorSave(self):
        """
        Test multi-vector save, load and upsert after load
        """

        with tempfile.TemporaryDirectory() as directory, self.multivector() as embeddings:
            # Index data, save and load
            embeddings.index(self.data[:2])
            original = embeddings.multivector.score("virus cases", ["0", "1"])
            embeddings.save(directory)
            self.assertTrue(os.path.isfile(os.path.join(directory, "multivector")))
            embeddings.load(directory)
            self.assertEqual(embeddings.multivector.score("virus cases", ["0", "1"]), original)

            # Upsert after load
            embeddings.upsert([("0", self.data[4])])
            self.assertEqual(embeddings.multivector.score("lottery ticket", ["0", "1"])[0][0], "0")

    def testMultiVectorScore(self):
        """
        Test stored scores against freshly encoded candidates
        """

        for content in [True, False]:
            with self.multivector(content) as embeddings:
                # Index data and encode the same data
                embeddings.index(self.data)
                store = embeddings.multivector
                ids = [str(x) if content else x for x in range(len(self.data))]
                rows = store.encoder.encode(self.data, "data")

                # Stored scores match scores of the freshly encoded rows
                for query in ["lottery ticket", "ice shelf", "bear attack"]:
                    queries = store.encoder.encode([query], "query")
                    fresh = [(ids[index], score) for index, score in store.encoder.score(queries, rows, None)[0]]
                    stored = store.score(query, ids)
                    self.assertEqual([uid for uid, _ in stored], [uid for uid, _ in fresh])
                    for (uid, score), (expectedid, expected) in zip(stored, fresh):
                        self.assertEqual(uid, expectedid)
                        self.assertLessEqual(abs(score - expected), 0.02)

    def testMultiVectorSettings(self):
        """
        Test component settings are not passed to LateEncoder
        """

        # Backend and custom columns configure the component, not the encoder
        with tempfile.TemporaryDirectory() as directory, patch("txtai.multivector.numpy.LateEncoder") as encoder:
            encoder.return_value = LateEncoder("neuml/colbert-bert-tiny", gpu=False)
            with Embeddings(keyword=True, columns={"text": "body"}, multivector={"backend": "numpy"}) as embeddings:
                embeddings.index([{"body": self.data[0]}])
                encoder.assert_called_once_with()
                self.assertEqual(len(embeddings.multivector.offsets), 2)

                # Settings stored with the index are filtered again on load
                embeddings.save(directory)
                embeddings.load(directory)
                self.assertEqual(encoder.call_count, 2)
                encoder.assert_called_with()

    def testMultiVectorShortcut(self):
        """
        Test shortcut configuration uses LateEncoder defaults
        """

        # True and an empty dict create the encoder with no arguments
        for config in [True, {}]:
            with patch("txtai.multivector.numpy.LateEncoder") as encoder:
                encoder.return_value = LateEncoder("neuml/colbert-bert-tiny", gpu=False)
                with Embeddings(keyword=True, multivector=config) as embeddings:
                    embeddings.index(self.data[:1])
                    encoder.assert_called_once_with()
                    self.assertEqual(embeddings.config["multivector"], {"backend": "numpy"})
                    self.assertEqual(len(embeddings.multivector.offsets), 2)

    def testMultiVectorStorage(self):
        """
        Test quantized multi-vector storage and padding removal
        """

        # Index two rows with fixed encoded values
        rows = torch.tensor([[[1.0, 0.5, -1.0], [0.0, 0.0, 0.0]], [[0.25, -0.5, 0.125], [0.0, 0.0, 0.0]]], dtype=torch.float32)
        with self.multivector() as embeddings, patch("txtai.multivector.numpy.LateEncoder.encode", return_value=rows):
            embeddings.index(self.data[:2])
            store = embeddings.multivector

            # Stored arrays equal the expected quantized values without padding
            tokens = np.array([[127, 64, -127], [64, -127, 32]], dtype=np.int8)
            scales = np.array([1.0, 0.5], dtype=np.float16)
            offsets = np.array([0, 1, 2], dtype=np.int64)
            self.assertEqual(store.tokens.dtype, tokens.dtype)
            self.assertEqual(store.scales.dtype, scales.dtype)
            self.assertEqual(store.offsets.dtype, offsets.dtype)
            np.testing.assert_array_equal(store.tokens, tokens)
            np.testing.assert_array_equal(store.scales, scales)
            np.testing.assert_array_equal(store.offsets, offsets)

    def testMultiVectorUpsert(self):
        """
        Test multi-vector upsert replaces and appends rows
        """

        for content in [True, False]:
            with self.multivector(content, batch=1) as embeddings:
                # Upsert a replaced row and a new row
                embeddings.upsert([("a", self.data[0]), ("b", self.data[1])])
                embeddings.upsert([("a", self.data[4]), ("c", self.data[3])])
                store = embeddings.multivector
                self.assertEqual(len(store.offsets), 5)
                self.assertEqual(store.offsets[0], store.offsets[1])
                self.assertGreater(store.offsets[3], store.offsets[2])
                self.assertEqual(store.score("lottery ticket", ["a", "b", "c"])[0][0], "a")
                self.assertEqual(embeddings.count(), 3)

                # Delete an existing and a missing id
                embeddings.delete(["b", "missing"])
                self.assertEqual(store.offsets[1], store.offsets[2])
                self.assertEqual({uid for uid, _ in store.score("lottery ticket", ["a", "b", "c"])}, {"a", "c"})

    def testNotImplemented(self):
        """
        Test exceptions for non-implemented multi-vector methods
        """

        store = MultiVector(None, {})
        self.assertRaises(NotImplementedError, store.insert, None, None)
        self.assertRaises(NotImplementedError, store.delete, None)
        self.assertRaises(NotImplementedError, store.score, None, None)
        self.assertRaises(NotImplementedError, store.search, None)
        self.assertRaises(NotImplementedError, store.save, None)
        self.assertRaises(NotImplementedError, store.load, None)
        self.assertRaises(NotImplementedError, store.close)

    def testRouteBatches(self):
        """
        Test several queries share document batches bounded by batchsize
        """

        queries = ["lottery ticket", "ice shelf", "bear attack"]
        for content in [True, False]:
            with self.componentonly(content) as embeddings:
                embeddings.index(self.data)
                store = embeddings.multivector
                expected = [store.search(query, 3) for query in queries]
                with patch.object(store, "batchsize", 2), patch.object(store.encoder, "score", wraps=store.encoder.score) as score:
                    actual = embeddings.batchsearch(queries, 3)
                    self.assertEqual(score.call_count, 3)
                    self.assertTrue(all(call.args[1].shape[0] <= 2 for call in score.call_args_list))
                for rows, single in zip(actual, expected):
                    self.assertResults([(row["id"], row["score"]) for row in rows] if content else rows, single)

    def testRouteBatchsearch(self):
        """
        Test component-only batch search matches individual searches
        """

        queries = ["lottery ticket", "ice shelf", "bear attack"]
        for content in [True, False]:
            with self.componentonly(content) as embeddings:
                embeddings.index(self.data)
                expected = [self.routed(embeddings, query, 3) for query in queries]
                actual = embeddings.batchsearch(queries, 3)
                for query, rows, single in zip(queries, actual, expected):
                    rows = [(row["id"], row["score"]) for row in rows] if content else rows
                    self.assertResults(rows, single)
                    self.assertResults(rows, embeddings.multivector.search(query, 3))
                self.assertEqual(embeddings.batchsearch([]), [])

    def testRouteBatchsearchLengths(self):
        """
        Test mixed-length query batches match individual component and routed searches
        """

        queries = ["lottery", "collapsed ice shelf", "The National Park Service warns against sacrificing slower friends in a bear attack"]
        with self.componentonly(False) as embeddings:
            embeddings.index(self.data)
            store = embeddings.multivector
            for actual, expected in [
                (store.batchsearch(queries, 3), [store.search(query, 3) for query in queries]),
                (embeddings.batchsearch(queries, 3), [self.routed(embeddings, query, 3) for query in queries]),
            ]:
                self.assertEqual(len(actual), len(queries))
                for rows, single in zip(actual, expected):
                    self.assertEqual([uid for uid, _ in rows], [uid for uid, _ in single])
                    np.testing.assert_allclose([score for _, score in rows], [score for _, score in single], rtol=0, atol=1e-6)

    def testRouteDelete(self):
        """
        Test component-only delete removes ids and reduces count
        """

        for content in [True, False]:
            with self.componentonly(content) as embeddings:
                embeddings.index([("a", self.data[0]), ("b", self.data[4]), ("c", self.data[1])])
                before = dict(embeddings.multivector.search("lottery ticket"))
                self.assertEqual(embeddings.count(), 3)
                self.assertEqual(embeddings.delete(["b", "missing"]), ["b"])
                self.assertEqual(embeddings.count(), 2)
                self.assertResults(
                    self.routed(embeddings, "lottery ticket", 3), sorted([(uid, before[uid]) for uid in ["a", "c"]], key=lambda row: -row[1])
                )
                embeddings.delete(["a", "c"])
                self.assertEqual(embeddings.count(), 0)
                self.assertEqual(embeddings.search("lottery ticket"), [])

    def testRouteDense(self):
        """
        Test a dense index ignores the multi-vector component
        """

        with self.multivector(False) as embeddings, Embeddings(path="sentence-transformers/nli-mpnet-base-v2", backend="numpy", gpu=False) as dense:
            embeddings.index(self.data)
            dense.index(self.data)
            with patch.object(embeddings.multivector.encoder, "score", side_effect=AssertionError("Component consulted")):
                self.assertResults(embeddings.search("lottery ticket", 3), dense.search("lottery ticket", 3))

    def testRouteEmpty(self):
        """
        Test component-only search with no stored rows
        """

        for content in [True, False]:
            with self.componentonly(content) as embeddings:
                self.assertEqual(embeddings.count(), 0)
                embeddings.index([])
                self.assertEqual(embeddings.multivector.search("lottery ticket"), [])
                embeddings.index(self.data[:1])
                embeddings.delete(["0" if content else 0])
                self.assertEqual(embeddings.search("lottery ticket"), [])
                self.assertEqual(embeddings.multivector.batchsearch(["ice shelf", "bear attack"]), [[], []])
                self.assertEqual(embeddings.multivector.batchsearch([]), [])

    def testRouteEmptyText(self):
        """
        Test component-only indexing preserves empty text instead of substituting the id
        """

        with self.componentonly() as embeddings:
            embeddings.index([("lottery ticket", {"text": ""}), ("a", {"text": self.data[4]})])
            self.assertEqual(embeddings.search("select text from txtai where id = 'lottery ticket'"), [{"text": ""}])
            store = embeddings.multivector
            rows = store.encoder.encode([""], "data").detach().cpu().numpy()[0]
            rows = rows[np.abs(rows).sum(axis=-1) > 0]
            scale = np.maximum(np.abs(rows).max(axis=1), 1e-12)
            tokens = np.clip(np.rint(rows / scale[:, None] * 127), -127, 127).astype(np.int8)
            np.testing.assert_array_equal(store.tokens[: store.offsets[1]], tokens)

    def testRouteKeyword(self):
        """
        Test a keyword index ignores the multi-vector component
        """

        for content in [True, False]:
            with self.componentonly(content, keyword=True) as embeddings, Embeddings(keyword=True, content=content) as keyword:
                embeddings.index(self.data)
                keyword.index(self.data)
                with patch.object(embeddings.multivector.encoder, "score", side_effect=AssertionError("Component consulted")):
                    self.assertResults(self.routed(embeddings, "lottery ticket", 3), self.routed(keyword, "lottery ticket", 3))

    def testRouteNonpositive(self):
        """
        Test routed search drops zero and negative MaxSim scores
        """

        for content in [True, False]:
            with self.componentonly(content) as embeddings:
                embeddings.index([("zero", self.data[0]), ("negative", self.data[1]), ("positive", self.data[4])])
                with patch.object(embeddings.multivector.encoder, "score", return_value=[[(0, 0.0), (1, -0.5), (2, 0.25)]]):
                    self.assertResults(self.routed(embeddings, "lottery ticket", 3), [("positive", 0.25)])
                with patch.object(embeddings.multivector.encoder, "score", return_value=[[(0, 0.0), (1, -0.5), (2, 0.0)]]):
                    self.assertEqual(embeddings.search("lottery ticket", 3), [])

    def testRouteNotImplemented(self):
        """
        Test the base component batch search requires an implementation
        """

        self.assertRaises(NotImplementedError, MultiVector(None, {}).batchsearch, ["lottery ticket"], 3)

    def testRouteOracle(self):
        """
        Test routed results against independent numpy MaxSim
        """

        for content in [True, False]:
            with self.componentonly(content) as embeddings:
                embeddings.index(self.data)
                store = embeddings.multivector
                ids = [str(x) if content else x for x in range(len(self.data))]
                for query in ["lottery ticket", "ice shelf", "bear attack"]:
                    queries = store.encoder.encode([query], "query").detach().cpu().numpy()[0]
                    queries = queries[np.abs(queries).sum(axis=-1) > 0]
                    expected = []
                    for index, uid in enumerate(ids):
                        start, end = store.offsets[index : index + 2]
                        rows = store.tokens[start:end].astype(np.float32) * (store.scales[start:end].astype(np.float32)[:, None] / 127)
                        score = float((queries @ rows.T).max(axis=1).mean())
                        if score > 0:
                            expected.append((uid, score))
                    expected.sort(key=lambda row: -row[1])
                    self.assertResults(self.routed(embeddings, query, len(self.data)), expected)

    def testRouteReindex(self):
        """
        Test component-only reindex compacts slots and preserves results
        """

        with self.componentonly() as embeddings:
            embeddings.index([("a", self.data[0]), ("b", self.data[4])])
            embeddings.delete(["a"])
            expected = embeddings.multivector.search("lottery ticket")
            embeddings.reindex(embeddings.config.copy())
            self.assertEqual(embeddings.database.ids(["b"]), [(0, "b")])
            self.assertEqual(embeddings.count(), 1)
            self.assertResults(self.routed(embeddings, "lottery ticket", 3), expected)

    def testRouteSave(self):
        """
        Test component-only save and load preserve search and allow upsert
        """

        for content in [True, False]:
            with tempfile.TemporaryDirectory() as directory, self.componentonly(content) as embeddings:
                embeddings.index([("a", self.data[0]), ("b", self.data[4])])
                expected = embeddings.multivector.search("lottery ticket")
                embeddings.save(directory)
                embeddings.load(directory)
                self.assertResults(self.routed(embeddings, "lottery ticket", 3), expected)
                self.assertEqual(embeddings.count(), 2)
                embeddings.upsert([("a", self.data[1])])
                self.assertResults(self.routed(embeddings, "lottery ticket", 3), embeddings.multivector.search("lottery ticket"))
                store = embeddings.multivector
            self.assertIsNone(store.encoder)
            self.assertIsNone(store.tokens)

    def testRouteSearch(self):
        """
        Test component-only search matches direct search with content on and off
        """

        for content in [True, False]:
            with self.componentonly(content) as embeddings:
                embeddings.index(self.data)
                self.assertIsNone(embeddings.ann)
                self.assertIsNone(embeddings.scoring)
                self.assertIsNone(embeddings.model)
                self.assertEqual(embeddings.count(), len(self.data))
                for limit in [0, 1, 3, len(self.data), 10]:
                    self.assertResults(self.routed(embeddings, "lottery ticket", limit), embeddings.multivector.search("lottery ticket", limit))
                expected = self.routed(embeddings, "lottery ticket", 3)
                rows = embeddings.search("lottery ticket", 3, weights=0.1)
                self.assertResults([(row["id"], row["score"]) for row in rows] if content else rows, expected)

    def testRouteSQL(self):
        """
        Test SQL similar joins component index ids to external document ids
        """

        with self.componentonly() as embeddings:
            embeddings.index([("a", self.data[0]), ("b", self.data[4]), ("c", self.data[1])])
            query = "select id, score from txtai where similar('lottery ticket') order by score desc limit 2"
            rows = embeddings.search(query)
            self.assertResults([(row["id"], row["score"]) for row in rows], embeddings.multivector.search("lottery ticket", 2))

    def testRouteSubindex(self):
        """
        Test a component-only top level takes precedence over the default subindex
        """

        for content in [True, False]:
            with self.componentonly(content, indexes={"keyword": {"keyword": True}}) as embeddings:
                embeddings.index(self.data)
                self.assertResults(self.routed(embeddings, "lottery ticket", 3), embeddings.multivector.search("lottery ticket", 3))
                rows = embeddings.search("lottery ticket", 3, index="keyword")
                self.assertEqual([row["id"] for row in rows] if content else [uid for uid, _ in rows], ["4" if content else 4])

    def testRouteUpsert(self):
        """
        Test component-only upsert replaces and appends documents
        """

        for content in [True, False]:
            with self.componentonly(content) as embeddings:
                embeddings.upsert([("a", self.data[0]), ("b", self.data[1])])
                embeddings.upsert([("a", self.data[4]), ("c", self.data[3])])
                expected = embeddings.multivector.search("lottery ticket")
                self.assertEqual([uid for uid, _ in expected][0], "a")
                self.assertEqual({uid for uid, _ in expected}, {"a", "b", "c"})
                self.assertEqual(embeddings.count(), 3)
                self.assertResults(self.routed(embeddings, "lottery ticket", 3), expected)

    def testSearchBatches(self):
        """
        Test search scores and limits across multiple batches
        """

        for content in [True, False]:
            with self.multivector(content) as embeddings:
                embeddings.index(self.data)
                store = embeddings.multivector
                with patch.object(store, "batchsize", len(self.data)):
                    expected = store.search("lottery ticket")
                with patch.object(store, "batchsize", 2), patch.object(store.encoder, "score", wraps=store.encoder.score) as score:
                    actual = store.search("lottery ticket")
                    self.assertEqual(score.call_count, 3)
                    self.assertTrue(all(call.args[1].shape[0] <= 2 for call in score.call_args_list))
                    self.assertEqual([uid for uid, _ in actual], [uid for uid, _ in expected])
                    np.testing.assert_allclose([value for _, value in actual], [value for _, value in expected], rtol=0, atol=1e-5)
                    for limit in [1, 3, 6, 10]:
                        limited = store.search("lottery ticket", limit)
                        self.assertEqual([uid for uid, _ in limited], [uid for uid, _ in expected[:limit]])
                        np.testing.assert_allclose([value for _, value in limited], [value for _, value in expected[:limit]], rtol=0, atol=1e-5)
                    self.assertEqual(store.search("lottery ticket", 0), [])

    def testSearchEmpty(self):
        """
        Test search with no stored rows and empty batches
        """

        with self.multivector() as embeddings:
            embeddings.index(self.data[:2])
            store = embeddings.multivector
            embeddings.delete(["0"])
            with patch.object(store, "batchsize", 1):
                self.assertEqual(store.search("ice shelf"), store.score("ice shelf", ["1"]))
            embeddings.delete(["1"])
            self.assertEqual(store.search("virus cases"), [])

    def testSearchOmissions(self):
        """
        Test search omits deleted and non-text documents
        """

        def transform(data):
            return np.array([[len(value), 1] for value in data], dtype=np.float32)

        for content in [True, False]:
            with Embeddings(
                method="external",
                transform=transform,
                backend="numpy",
                content=content,
                multivector={"path": "neuml/colbert-bert-tiny", "gpu": False},
            ) as embeddings:
                embeddings.index([("object", {"object": b"bytes"}), ("deleted", self.data[0]), ("text", self.data[4])])
                embeddings.delete(["deleted"])
                store = embeddings.multivector
                expected = store.score("lottery ticket", ["object", "deleted", "text"])
                self.assertEqual([uid for uid, _ in expected], ["text"])
                self.assertEqual(store.search("lottery ticket"), expected)

    def testSearchOracle(self):
        """
        Test search values against independent MaxSim and supplied-id scoring
        """

        for content in [True, False]:
            with self.multivector(content) as embeddings:
                embeddings.index(self.data)
                store = embeddings.multivector
                ids = [str(x) if content else x for x in range(len(self.data))]
                for query in ["lottery ticket", "ice shelf", "bear attack"]:
                    queries = store.encoder.encode([query], "query").detach().cpu().numpy()[0]
                    queries = queries[np.abs(queries).sum(axis=-1) > 0]
                    expected = []
                    for index, uid in enumerate(ids):
                        start, end = store.offsets[index : index + 2]
                        rows = store.tokens[start:end].astype(np.float32) * (store.scales[start:end].astype(np.float32)[:, None] / 127)
                        expected.append((uid, float((queries @ rows.T).max(axis=1).mean())))
                    expected.sort(key=lambda row: -row[1])
                    actual = store.search(query, None)
                    self.assertEqual([uid for uid, _ in actual], [uid for uid, _ in expected])
                    np.testing.assert_allclose([value for _, value in actual], [value for _, value in expected], rtol=0, atol=1e-5)
                    scored = store.score(query, ids)
                    self.assertEqual([uid for uid, _ in actual], [uid for uid, _ in scored])
                    np.testing.assert_allclose([value for _, value in actual], [value for _, value in scored], rtol=0, atol=1e-5)

    def testStoredRowsParity(self):
        """
        Test stored rows are byte-equal with and without a dense model
        """

        for content in [True, False]:
            with self.componentonly(content) as embeddings, self.multivector(content) as dense:
                embeddings.index(self.data)
                dense.index(self.data)
                for name in ["tokens", "scales", "offsets"]:
                    self.assertEqual(getattr(embeddings.multivector, name).tobytes(), getattr(dense.multivector, name).tobytes())

    def assertResults(self, actual, expected):
        """
        Compares ranked ids and scores.

        Args:
            actual: actual results
            expected: expected results
        """

        self.assertEqual([uid for uid, _ in actual], [uid for uid, _ in expected])
        np.testing.assert_allclose([score for _, score in actual], [score for _, score in expected], rtol=0, atol=1e-5)

    def componentonly(self, content=True, **kwargs):
        """
        Creates an embeddings instance without a dense model.

        Args:
            content: enable content storage
            kwargs: additional configuration

        Returns:
            Embeddings
        """

        return Embeddings(defaults=False, content=content, multivector={"path": "neuml/colbert-bert-tiny", "gpu": False}, **kwargs)

    def routed(self, embeddings, query, limit):
        """
        Reads ids and scores from a routed search.

        Args:
            embeddings: embeddings instance
            query: query text
            limit: maximum results

        Returns:
            ranked ids and scores
        """

        rows = embeddings.search(query, limit)
        return [(row["id"], row["score"]) for row in rows] if embeddings.database else rows

    def multivector(self, content=True, **kwargs):
        """
        Creates an embeddings instance with a multi-vector index.

        Args:
            content: enable content storage, defaults to True
            kwargs: additional configuration

        Returns:
            Embeddings
        """

        return Embeddings(
            path="sentence-transformers/nli-mpnet-base-v2",
            backend="numpy",
            gpu=False,
            content=content,
            multivector={"path": "neuml/colbert-bert-tiny", "gpu": False},
            **kwargs,
        )
