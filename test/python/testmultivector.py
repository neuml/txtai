"""
Multi-vector module tests
"""

import gc
import os
import sys
import tempfile
import unittest
import weakref

from contextlib import contextmanager
from itertools import product
from unittest.mock import Mock, patch

import numpy as np
import torch

from txtai.embeddings import Embeddings
from txtai.models import PoolingFactory
from txtai.multivector import MultiVector, MultiVectorFactory, NumPy, Torch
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

        # Load each model once and share it across tests
        models, create = {}, PoolingFactory.create

        def load(config):
            key = str(config)
            if key not in models:
                models[key] = create(config)
            return models[key]

        loader = patch.object(PoolingFactory, "create", side_effect=load)
        loader.start()
        cls.addClassCleanup(loader.stop)

    def testBackendFiles(self):
        """
        Test byte-equal files and mutation after loading with either backend
        """

        for content, source in product([True, False], ("numpy", "torch")):
            target = "torch" if source == "numpy" else "numpy"
            with tempfile.TemporaryDirectory() as directory, self.componentonly(content, source) as reference, self.componentonly(
                content, target
            ) as embeddings:
                reference.index(list(enumerate(self.data)))
                reference.save(directory)
                path = os.path.join(directory, "multivector")
                embeddings.load(directory, config={"multivector": {"backend": target, "path": "neuml/colbert-bert-tiny", "gpu": False}})
                embeddings.multivector.save(path + ".other")
                with open(path, "rb") as left, open(path + ".other", "rb") as right:
                    self.assertEqual(left.read(), right.read())
                embeddings.save(os.path.join(directory, "target"))
                embeddings.load(os.path.join(directory, "target"))
                for index in [reference, embeddings]:
                    index.upsert([(0, self.data[3]), (6, self.data[0])])
                    index.delete([1, 1])
                ids = [str(x) if content else x for x in [0, 2, 3, 4, 5, 6]]
                self.assertResults(embeddings.multivector.score("virus", ids), reference.multivector.score("virus", ids))
                self.assertResults(embeddings.multivector.search("bear"), reference.multivector.search("bear"))
                np.testing.assert_array_equal(embeddings.multivector.offsets, reference.multivector.offsets)

    def testBackendParity(self):
        """
        Test candidate lists, mixed lengths and bounded batches with custom columns
        """

        for content in [True, False]:
            with self.componentonly(content, columns={"text": "body"}, batch=1) as reference, self.componentonly(
                content, "torch", columns={"text": "body"}, batch=1
            ) as embeddings:
                documents = [(i, {"body": text}) for i, text in enumerate(["ice", self.data[0] * 100, self.data[3], "", ["ice", "shelf"]])]
                for index in [reference, embeddings]:
                    index.index(documents + [(5, {"object": 123}), (6, {"object": 456})])
                    index.multivector.batchsize, index.multivector.encoder.scansize = 2, 2**11
                for deleted in [False, True]:
                    if deleted:
                        for index in [reference, embeddings]:
                            index.delete([1, 1])
                            index.upsert([(2, {"body": self.data[0]})])
                    store, expected = embeddings.multivector, reference.multivector
                    self.assertIsInstance(store, Torch)
                    self.assertEqual((store.tokens.dtype, store.scales.dtype), (torch.int8, torch.float16))
                    self.assertEqual((store.tokens.device, store.scales.device), (store.encoder.device,) * 2)
                    self.assertIsInstance(store.offsets, np.ndarray)
                    self.assertEqual(store.offsets.dtype, np.int64)
                    for name in ["tokens", "scales"]:
                        self.assertIsInstance(store.numpy(getattr(store, name)), np.ndarray)
                        np.testing.assert_array_equal(store.numpy(getattr(store, name)), getattr(expected, name))
                    # Rows follow the order of the supplied slots
                    slots = [2, 0, 2, 4]
                    for index in [store, expected]:
                        *arrays, offsets = index.rows(np.array(slots))
                        for actual, values in zip(arrays, [expected.tokens, expected.scales]):
                            matches = [values[expected.offsets[x] : expected.offsets[x + 1]] for x in slots]
                            np.testing.assert_array_equal(index.numpy(actual), np.concatenate(matches))
                            self.assertEqual(np.diff(offsets).tolist(), [len(x) for x in matches])
                    for query in ["virus", "ice shelf"]:
                        for candidates, limit in product([[2, 0, 2, 1], [4, 3, 1, 0, 2], [1], [2]], [None, 0, 1, 3, 20]):
                            ids = [str(x) if content else x for x in candidates]
                            self.assertResults(store.score(query, ids, limit), expected.score(query, ids, limit))
                            self.assertResults(store.search(query, limit), expected.search(query, limit))
                    for actual, matches in zip(store.batchsearch(["virus", "ice shelf"], 3), expected.batchsearch(["virus", "ice shelf"], 3)):
                        self.assertResults(actual, matches)

    def testCandidateScoreBatches(self):
        """
        Test that candidate scoring bounds document batches and ranks ties across batch boundaries.
        """

        # The first batch has a long document and the best match is in the last batch.
        texts = ["north"] * 257
        texts[0], texts[128], texts[-1] = " ".join(["north"] * 32), "west", "east"
        ids = [f"doc{i:03}" for i in range(len(texts))]
        documents = dict(zip(ids, texts))

        for content, backend in product([False, True], ("numpy", "torch")):
            with self.subTest(content=content, backend=backend), self.localvectors(content, backend) as embeddings:
                embeddings.index(list(documents.items()))
                store = embeddings.multivector

                # These unit vectors are exactly representable with the store's quantization.
                # A single LateEncoder.score call gives the original ranking, including ties at the cutoff.
                ordered = [uid for _, uid in embeddings.database.ids(ids)] if content else embeddings.ids
                rows = store.encoder.encode([documents[uid] for uid in ordered], "data")
                query = store.encoder.encode(["east"], "query")
                for limit in [None, 0, 1, 4, 128, len(ids) + 1]:
                    with self.subTest(limit=limit):
                        expected = [(ordered[i], score) for i, score in store.encoder.score(query, rows, limit)[0]]
                        store.encoder.model.encode.reset_mock()
                        with patch.object(store, "interact", wraps=store.interact) as interact:
                            actual = store.score("east", ids, limit)
                        self.assertEqual(actual, expected)

                        if limit == 4:
                            store.encoder.model.encode.assert_called_once_with(["east"], category="query")
                            self.assertEqual([len(call.args[3]) - 1 for call in interact.call_args_list], [128, 128, 1])

                # Batches are also limited by rows padded to the longest document
                with patch.object(store.encoder, "scansize", 64), patch.object(store, "interact", wraps=store.interact) as interact:
                    self.assertEqual(store.score("east", ids), expected)
                    lengths = [np.diff(call.args[3]) for call in interact.call_args_list]
                    self.assertEqual(sum(len(x) for x in lengths), len(ids))
                    self.assertTrue(all(len(x) == 1 or len(x) * max(x) <= 64 // store.tokens.shape[1] for x in lengths))

    def testCandidateScoreRoundTrip(self):
        """
        Compare both scoring paths to per-document MaxSim after loading quantized token rows.
        """

        documents = [("a", "rising falling"), ("b", "falling"), ("c", "west"), ("d", "southwest")]
        ids = [uid for uid, _ in documents]
        queries = ["north", "east north"]
        with tempfile.TemporaryDirectory() as directory, self.localvectors(True) as embeddings:
            embeddings.index(documents)
            embeddings.save(directory)
            embeddings.load(directory)
            store = embeddings.multivector

            # The reference uses each document's own unpadded rows and per-row scales.
            # The two query lengths also exercise the padded query dimension in batchsearch.
            expected = [self.reference(store, query, ids) for query in queries]
            self.assertGreater(len(np.unique(store.scales)), 1)
            self.assertLess(expected[0][-1][1], 0)

            candidates = ["d", "b", "a"]
            for size, batches in [(1, [1, 1, 1, 1]), (2, [1, 2, 1]), (len(ids), [2, 2])]:
                with self.subTest(batchsize=size), patch.object(store, "batchsize", size), patch.object(
                    store.encoder, "scansize", 3 * size
                ), patch.object(store, "interact", wraps=store.interact) as interact, patch.object(
                    store.encoder, "rank", wraps=store.encoder.rank
                ) as rank:
                    # Three query tokens in total, padded document rows are limited to size
                    scanned = store.batchsearch(queries, 3)
                    self.assertEqual([len(call.args[3]) - 1 for call in interact.call_args_list], batches)
                    self.assertEqual(rank.call_args.args[0].shape, (2, 4))
                    for query, ranked, matches in zip(queries, expected, scanned):
                        # Batch search returns internal slots, candidate scoring resolves external ids.
                        self.assertResults([(ids[i], score) for i, score in matches], ranked[:3])
                        self.assertResults(store.score(query, candidates), [(uid, score) for uid, score in ranked if uid in candidates])

            # A query without token vectors scores zero and leaves the other queries unchanged
            vectors = store.encoder.encode(["north"], "query")
            with patch.object(store.encoder, "encode", return_value=torch.cat((torch.zeros_like(vectors), vectors))):
                empty, scanned = store.batchsearch(["empty", "north"])
                self.assertEqual([score for _, score in empty], [0.0] * len(ids))
                self.assertResults([(ids[i], score) for i, score in scanned], expected[0])

    def testCandidateScoreSections(self):
        """
        Test that a candidate id resolves to every indexed section even across scoring batches.
        """

        # The first and third sections share an external id but point to different token rows.
        documents = [("article", "east"), ("other", "north"), ("article", "west"), ("outside", "east")]
        expected = [("article", 1.0), ("other", 0.0), ("article", -1.0)]
        for content in [False, True]:
            with self.subTest(content=content), self.localvectors(content) as embeddings:
                embeddings.index(documents)
                store = embeddings.multivector
                with patch.object(store, "batchsize", 1):
                    # Repeated requested ids must neither duplicate nor collapse the stored sections.
                    ids = ["article", "other", "article"]
                    self.assertEqual(store.score("east", ids), expected)
                    self.assertEqual(store.score("east", ids, 2), expected[:2])
                    self.assertEqual(store.score("east", ["article"]), [expected[0], expected[2]])

    def testCandidateScoreSubset(self):
        """
        Test external candidate resolution across deleted and non-text slots with different batch sizes.
        """

        documents = [("a", "west"), ("removed", "east"), ("object", {"object": b"bytes"}), ("b", "north"), ("omitted", "east"), ("c", "east north")]
        for content in [False, True]:
            with self.subTest(content=content), self.localvectors(content) as embeddings:
                embeddings.index(documents)
                embeddings.delete(["removed"])
                store = embeddings.multivector
                ids = ["c", "missing", "removed", "object", "a", "b"]

                # Two query tokens distinguish mean MaxSim from taking the single largest dot product.
                expected = [("c", 1.0), ("b", 0.5), ("a", -0.5)]
                for size in [1, 2, len(ids)]:
                    with self.subTest(batchsize=size), patch.object(store, "batchsize", size):
                        self.assertEqual(store.score("east north", iter(ids)), expected)
                        self.assertEqual(store.score("east north", ids, 2), expected[:2])
                store.encoder.model.encode.reset_mock()
                self.assertEqual(store.score("east north", ["removed", "missing", "object"]), [])
                store.encoder.model.encode.assert_not_called()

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
        for name in ["encoder", "embeddings", "tokens", "scales", "offsets"]:
            with self.subTest(attribute=name):
                self.assertIsNone(getattr(store, name))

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
        Test absent and falsy configuration disable indexing and saving
        """

        for label, config in [("absent", {}), ("false", {"multivector": False}), ("none", {"multivector": None}), ("zero", {"multivector": 0})]:
            with tempfile.TemporaryDirectory() as directory, self.subTest(configuration=label), Embeddings(
                keyword=True, content=True, **config
            ) as embeddings:
                self.assertIsNone(embeddings.multivector)
                embeddings.index(self.data[:2])
                self.assertIsNone(embeddings.multivector)
                embeddings.save(directory)
                self.assertFalse(os.path.exists(os.path.join(directory, "multivector")))
                self.assertEqual(sorted(os.listdir(directory)), ["config.json", "documents", "scoring", "scoring.terms"])
                embeddings.load(directory)
                self.assertIsNone(embeddings.multivector)

    def testMultiVectorDtype(self):
        """
        Test scores match the query dtype
        """

        for backend in ["numpy", "torch"]:
            with self.subTest(backend=backend), self.componentonly(backend=backend) as embeddings:
                embeddings.index(self.data[:2])
                store = embeddings.multivector
                query = store.encoder.encode(["virus cases"], "query")
                expected = store.score("virus cases", ["0", "1"])

                # Rows are converted to the query dtype
                with patch.object(store.encoder, "encode", return_value=query.to(torch.float64)), patch.object(
                    store.encoder, "rank", wraps=store.encoder.rank
                ) as rank:
                    self.assertResults(store.score("virus cases", ["0", "1"]), expected)
                    self.assertResults(store.search("virus cases"), expected)
                    self.assertEqual([call.args[0].dtype for call in rank.call_args_list], [np.float64, np.float64])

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

                # Score the search ids in one batch
                with patch.object(store, "interact", wraps=store.interact) as interact:
                    ranked = store.score("lottery ticket", ids)
                    self.assertEqual(interact.call_count, 1)
                self.assertEqual({uid for uid, _ in ranked}, set(ids))
                self.assertEqual(ranked[0][0], "4" if content else 4)
                self.assertEqual(ranked, sorted(ranked, key=lambda row: -row[1]))

                # Limits, empty and unknown ids
                self.assertEqual(store.score("lottery ticket", ids, 1), ranked[:1])
                self.assertEqual(store.score("lottery ticket", []), [])
                self.assertEqual(store.score("lottery ticket", ["unknown"]), [])
                self.assertEqual(len(store.offsets), len(self.data) + 1)

    def testMultiVectorLibrary(self):
        """
        Test the NumPy backend scores without Torch once queries are encoded
        """

        for content in [True, False]:
            with self.subTest(content=content), self.componentonly(content) as embeddings:
                embeddings.index(self.data)
                store = embeddings.multivector
                self.assertFalse(hasattr(sys.modules[type(store).__module__], "torch"))
                ids = [str(x) if content else x for x in range(len(self.data))]
                expected = store.score("ice shelf", ids)

                # Fails when scoring uses the late encoder's Torch operations
                names = ["flatten", "interact", "maxsim", "score"]
                with patch.multiple(store.encoder, **{name: Mock(side_effect=AssertionError("Torch scoring used")) for name in names}):
                    self.assertResults(store.score("ice shelf", ids), expected)
                    self.assertResults(store.search("ice shelf"), expected)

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

        for backend in ("numpy", "torch"):
            # Index metadata, an object and tokens
            with self.componentonly(backend=backend, batch=1) as embeddings:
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
                embeddings.index([("a", {"object": 12}), ("b", {"object": 34})])
                self.assertEqual(embeddings.multivector.search("virus"), [])
                self.assertEqual(embeddings.multivector.batchsearch([]), [])
                self.assertEqual(embeddings.multivector.score("virus", []), [])
                self.assertEqual(embeddings.multivector.score("virus", ["a", "missing"]), [])
                embeddings.upsert([("new", self.data[0])])
                self.assertEqual(embeddings.multivector.search("virus")[0][0], "new")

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
        Test directory and archive round trips and upsert after load
        """

        for storage, content, filename, artifact, ids in [
            ("directory", True, ".", "multivector", ["0", "1"]),
            ("archive", False, "index.tar.gz", "index.tar.gz", [0, 1]),
        ]:
            with tempfile.TemporaryDirectory() as directory, self.subTest(storage=storage), self.multivector(content, batch=1) as embeddings:
                embeddings.index(self.data[:2])
                original = embeddings.multivector.score("virus cases", ids)
                path = os.path.join(directory, filename)
                embeddings.save(path)
                self.assertTrue(os.path.isfile(os.path.join(directory, artifact)))
                embeddings.load(path)
                self.assertEqual(embeddings.multivector.score("virus cases", ids), original)
                self.assertEqual(len(embeddings.multivector.offsets), 3)
                embeddings.upsert([(ids[0], self.data[4]), (ids[1], self.data[3])])
                self.assertEqual(len(embeddings.multivector.offsets), 5)
                self.assertEqual(embeddings.multivector.score("lottery ticket", ids)[0][0], ids[0])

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
        Test backend, column and shortcut settings stay out of encoder arguments
        """

        for label, config, data in [
            ("backend and custom columns", {"multivector": {"backend": "numpy"}, "columns": {"text": "body"}}, [{"body": self.data[0]}]),
            ("true shortcut", {"multivector": True}, self.data[:1]),
            ("empty dict shortcut", {"multivector": {}}, self.data[:1]),
        ]:
            with tempfile.TemporaryDirectory() as directory, self.subTest(configuration=label), patch(
                "txtai.multivector.numpy.LateEncoder"
            ) as encoder:
                encoder.return_value = LateEncoder("neuml/colbert-bert-tiny", gpu=False)
                with Embeddings(keyword=True, **config) as embeddings:
                    embeddings.index(data)
                    encoder.assert_called_once_with()
                    self.assertEqual(embeddings.config["multivector"], {"backend": "numpy"})
                    self.assertEqual(len(embeddings.multivector.offsets), 2)
                    embeddings.save(directory)
                    embeddings.load(directory)
                    self.assertEqual(encoder.call_count, 2)
                    encoder.assert_called_with()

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

    def testNonPositiveLimit(self):
        """
        Test nonpositive limits return empty results without encoding queries
        """

        documents = [("a", "east"), ("b", "north"), ("c", "west")]

        for content, backend in product([False, True], ("numpy", "torch")):
            with self.subTest(content=content, backend=backend), self.localvectors(content, backend) as embeddings:
                embeddings.index(documents)
                store = embeddings.multivector
                store.encoder.model.encode.reset_mock()

                for limit in [0, -1, -10]:
                    self.assertEqual(embeddings.search("east", limit), [])
                    self.assertEqual(embeddings.batchsearch(["east", "north"], limit), [[], []])
                    self.assertEqual(store.search("east", limit), [])
                    self.assertEqual(store.batchsearch(["east", "north"], limit), [[], []])

                store.encoder.model.encode.assert_not_called()

    def testNotImplemented(self):
        """
        Test exceptions for non-implemented multi-vector methods
        """

        store = MultiVector(None, {})
        self.assertRaises(NotImplementedError, store.insert, None, None)
        self.assertRaises(NotImplementedError, store.delete, None)
        self.assertRaises(NotImplementedError, store.score, None, None)
        self.assertRaises(NotImplementedError, store.search, None)
        self.assertRaises(NotImplementedError, store.batchsearch, ["lottery ticket"], 3)
        self.assertRaises(NotImplementedError, store.save, None)
        self.assertRaises(NotImplementedError, store.load, None)
        self.assertRaises(NotImplementedError, store.close)

    def testRouteBatches(self):
        """
        Test routed limits and mixed-length queries share bounded document batches
        """

        queries = ["lottery", "collapsed ice shelf", self.data[3]]
        for content in [True, False]:
            with self.subTest(content=content), self.componentonly(content) as embeddings:
                embeddings.index(self.data)
                store = embeddings.multivector
                self.assertIsNone(embeddings.ann)
                self.assertIsNone(embeddings.scoring)
                self.assertIsNone(embeddings.model)
                self.assertEqual(embeddings.count(), len(self.data))
                self.assertEqual(store.search(queries[0], 0), [])
                for limit in [0, 1, 3, 6, 10]:
                    with self.subTest(limit=limit):
                        expected = [store.search(query, limit) for query in queries]
                        for query, single in zip(queries, expected):
                            self.assertResults(self.results(embeddings, embeddings.search(query, limit)), single)
                        for rows, single in zip(store.batchsearch(queries, limit), [store.batchsearch([q], limit)[0] for q in queries]):
                            self.assertResults(rows, single, 1e-6)
                        for rows, single in zip(embeddings.batchsearch(queries, limit), expected):
                            self.assertResults(self.results(embeddings, rows), single, 1e-6)
                        with patch.object(store.encoder, "scansize", 1), patch.object(store, "interact", wraps=store.interact) as interact:
                            actual = embeddings.batchsearch(queries, limit)
                            self.assertEqual(interact.call_count, len(self.data) if limit > 0 else 0)
                            self.assertResults(store.search(queries[0], limit), expected[0])
                        self.assertEqual(len(actual), len(queries))
                        for rows, single in zip(actual, expected):
                            self.assertResults(self.results(embeddings, rows), single, 1e-6)
                self.assertEqual(embeddings.batchsearch([]), [])
                rows = embeddings.search(queries[0], 3, weights=0.1)
                self.assertResults(self.results(embeddings, rows), store.search(queries[0], 3))

    def testRouteEmptyText(self):
        """
        Test empty text is encoded without substituting the id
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

    def testRouteIndexes(self):
        """
        Test top-level dense and keyword indexes ignore the component
        """

        for label, content, config in [
            ("default", True, {"dense": True}),
            ("dense", False, {"path": "sentence-transformers/nli-mpnet-base-v2", "method": "transformers", "backend": "numpy", "gpu": False}),
            ("keyword", True, {"keyword": True}),
            ("keyword", False, {"keyword": True}),
        ]:
            with self.subTest(index=label, content=content), self.componentonly(content, **config) as embeddings, Embeddings(
                content=content, **config
            ) as reference:
                embeddings.index(self.data)
                reference.index(self.data)
                with patch.object(embeddings.multivector.encoder, "encode", side_effect=AssertionError("Component consulted")):
                    self.assertResults(
                        self.results(embeddings, embeddings.search("lottery ticket", 3)),
                        self.results(reference, reference.search("lottery ticket", 3)),
                    )

    def testRouteNonpositive(self):
        """
        Test routed search drops zero and negative MaxSim scores
        """

        for content in [True, False]:
            with self.subTest(content=content), self.componentonly(content) as embeddings:
                embeddings.index([("zero", self.data[0]), ("negative", self.data[1]), ("positive", self.data[4])])
                for label, positive, expected in [("positive remains", 0.25, [("positive", 0.25)]), ("all nonpositive", 0.0, [])]:
                    with self.subTest(scores=label), patch.object(embeddings.multivector, "interact", return_value=np.array([[0.0, -0.5, positive]])):
                        self.assertResults(self.results(embeddings, embeddings.search("lottery ticket", 3)), expected)

    def testRouteReference(self):
        """
        Test component-only results against independent MaxSim
        """

        for content in [True, False]:
            with self.subTest(content=content), self.componentonly(content) as embeddings:
                embeddings.index(self.data)
                self.assertIsNone(embeddings.model)
                self.assertIsNone(embeddings.ann)
                ids = [str(x) if content else x for x in range(len(self.data))]
                for query in ["lottery ticket", "ice shelf", "bear attack"]:
                    expected = self.reference(embeddings.multivector, query, ids)
                    self.assertResults(embeddings.multivector.score(query, ids), expected)
                    self.assertResults(self.results(embeddings, embeddings.search(query, len(self.data))), expected)
                    self.assertResults(self.results(embeddings, embeddings.batchsearch([query], len(self.data))[0]), expected)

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
            self.assertResults(self.results(embeddings, embeddings.search("lottery ticket", 3)), expected)

    def testRouteSave(self):
        """
        Test component-only save, load, upsert and close preserve results and release arrays
        """

        for content in [True, False]:
            with tempfile.TemporaryDirectory() as directory, self.componentonly(content) as embeddings:
                embeddings.index([("a", self.data[0]), ("b", self.data[4])])
                expected = embeddings.multivector.search("lottery ticket")
                embeddings.save(directory)
                embeddings.load(directory)
                self.assertResults(self.results(embeddings, embeddings.search("lottery ticket", 3)), expected)
                self.assertEqual(embeddings.count(), 2)
                embeddings.upsert([("a", self.data[1])])
                self.assertResults(self.results(embeddings, embeddings.search("lottery ticket", 3)), embeddings.multivector.search("lottery ticket"))
                store = embeddings.multivector
            self.assertIsNone(store.encoder)
            self.assertIsNone(store.tokens)

    def testRouteSQL(self):
        """
        Test SQL similar joins component index ids to external document ids
        """

        with self.componentonly() as embeddings:
            embeddings.index([("a", self.data[0]), ("b", self.data[4]), ("c", self.data[1])])
            rows = embeddings.search("select id, score from txtai where similar('lottery ticket') order by score desc limit 2")
            self.assertResults(self.results(embeddings, rows), embeddings.multivector.search("lottery ticket", 2))

    def testRouteSubindex(self):
        """
        Test a component-only top level takes precedence over the default subindex
        """

        for content in [True, False]:
            with self.subTest(content=content), self.componentonly(content, indexes={"keyword": {"keyword": True}}) as embeddings:
                embeddings.index(self.data)
                self.assertResults(
                    self.results(embeddings, embeddings.search("lottery ticket", 3)), embeddings.multivector.search("lottery ticket", 3)
                )
                rows = embeddings.search("lottery ticket", 3, index="keyword")
                self.assertEqual([uid for uid, _ in self.results(embeddings, rows)], ["4" if content else 4])

    def testRouteSubindexMissingText(self):
        """
        Test subindex results stay aligned with a component-only top level when documents have no text
        """

        indexes = {"labels": {"keyword": True, "columns": {"text": "label"}}}
        for content in [True, False]:
            with self.subTest(content=content), self.componentonly(content, indexes=indexes) as embeddings:
                embeddings.index(
                    [("a", {"text": self.data[0], "label": "red"}), ("b", {"label": "green"}), ("c", {"text": self.data[4], "label": "blue"})]
                )

                # Documents without text are skipped by subindexes, as they are by the top level
                self.assertEqual(embeddings.search("green", index="labels"), [])
                for label, uid in [("red", "a"), ("blue", "c")]:
                    rows = embeddings.search(label, index="labels")
                    self.assertEqual([x for x, _ in self.results(embeddings, rows)], [uid])

    def testRouteUpsertDelete(self):
        """
        Test empty component-only searches, upsert replacement and deletion
        """

        for content in [True, False]:
            with self.subTest(content=content), self.componentonly(content) as embeddings:
                self.assertEqual(embeddings.count(), 0)

                # Upsert into an empty index, then replace and append documents
                embeddings.upsert([("a", self.data[0]), ("b", self.data[1])])
                embeddings.upsert([("a", self.data[4]), ("c", self.data[3])])
                before = dict(embeddings.multivector.search("lottery ticket"))
                self.assertEqual(set(before), {"a", "b", "c"})
                self.assertEqual(embeddings.multivector.search("lottery ticket")[0][0], "a")
                self.assertEqual(embeddings.count(), 3)
                self.assertResults(self.results(embeddings, embeddings.search("lottery ticket", 3)), sorted(before.items(), key=lambda row: -row[1]))

                # Deleting present and missing ids preserves surviving scores
                self.assertEqual(embeddings.delete(["b", "missing"]), ["b"])
                self.assertEqual(embeddings.count(), 2)
                expected = sorted([(uid, before[uid]) for uid in ["a", "c"]], key=lambda row: -row[1])
                self.assertResults(self.results(embeddings, embeddings.search("lottery ticket", 3)), expected)
                embeddings.delete(["a", "c"])
                self.assertEqual(embeddings.count(), 0)
                self.assertEqual(embeddings.search("lottery ticket"), [])
                embeddings.index([])
                self.assertEqual(embeddings.multivector.search("lottery ticket"), [])
                self.assertEqual(embeddings.multivector.batchsearch(["ice shelf", "bear attack"]), [[], []])
                self.assertEqual(embeddings.multivector.batchsearch([]), [])

    def testSearchEmpty(self):
        """
        Test search with no stored rows and empty batches
        """

        with self.multivector() as embeddings:
            embeddings.index(self.data[:2])
            store = embeddings.multivector
            embeddings.delete(["0"])
            with patch.object(store.encoder, "scansize", 1):
                self.assertResults(store.search("ice shelf"), store.score("ice shelf", ["1"]))
            embeddings.delete(["1"])
            self.assertEqual(store.search("virus cases"), [])

    def testSearchOmissions(self):
        """
        Test search omits deleted and non-text documents
        """

        for content in [True, False]:
            with self.componentonly(content) as embeddings:
                embeddings.index([("object", {"object": b"bytes"}), ("deleted", self.data[0]), ("text", self.data[4])])
                embeddings.delete(["deleted"])
                store = embeddings.multivector
                expected = store.score("lottery ticket", ["object", "deleted", "text"])
                self.assertEqual([uid for uid, _ in expected], ["text"])
                self.assertResults(store.search("lottery ticket"), expected)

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

    def assertResults(self, actual, expected, atol=1e-5):
        """
        Compares ranked ids and scores.

        Args:
            actual: actual results
            expected: expected results
            atol: absolute score tolerance
        """

        self.assertEqual([uid for uid, _ in actual], [uid for uid, _ in expected])
        np.testing.assert_allclose([score for _, score in actual], [score for _, score in expected], rtol=0, atol=atol)

    def componentonly(self, content=True, backend="numpy", **kwargs):
        """
        Creates an embeddings instance with a multi-vector index and no default dense model.

        Args:
            content: enable content storage, defaults to True
            backend: multi-vector backend, defaults to numpy
            kwargs: additional configuration

        Returns:
            Embeddings
        """

        return Embeddings(content=content, multivector={"backend": backend, "path": "neuml/colbert-bert-tiny", "gpu": False}, **kwargs)

    @contextmanager
    def localvectors(self, content, backend="numpy"):
        """
        Build a local multi-vector index with axis-aligned and oblique unit vectors.
        """

        def encode(texts, **_):
            vectors = {
                "east": [1, 0],
                "west": [-1, 0],
                "north": [0, 1],
                "rising": [0.6, 0.8],
                "falling": [12 / 13, -5 / 13],
                "southwest": [-0.8, -0.6],
            }
            tokens = [text.split() for text in texts]
            rows = np.zeros((len(tokens), max(len(words) for words in tokens), 2), dtype=np.float32)
            for i, words in enumerate(tokens):
                rows[i, : len(words)] = [vectors[word] for word in words]
            return rows

        with patch("txtai.pipeline.text.lateencoder.PoolingFactory.create") as create:
            create.return_value.encode.side_effect = encode
            with self.componentonly(content, backend) as embeddings:
                yield embeddings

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
            method="transformers",
            backend="numpy",
            gpu=False,
            content=content,
            multivector={"path": "neuml/colbert-bert-tiny", "gpu": False},
            **kwargs,
        )

    def reference(self, store, query, ids):
        """
        Computes independent MaxSim over stored rows.

        Args:
            store: multi-vector component
            query: query text
            ids: stored document ids in index order

        Returns:
            Ranked ids and scores
        """

        queries = store.encoder.encode([query], "query").detach().cpu().numpy()[0]
        queries = queries[np.abs(queries).sum(axis=-1) > 0]
        expected = []
        for index, uid in enumerate(ids):
            start, end = store.offsets[index : index + 2]
            rows = store.tokens[start:end].astype(np.float32) * (store.scales[start:end].astype(np.float32)[:, None] / 127)
            expected.append((uid, float((queries @ rows.T).max(axis=1).mean())))
        return sorted(expected, key=lambda row: -row[1])

    def results(self, embeddings, rows):
        """
        Reads ranked ids and scores from search rows.

        Args:
            embeddings: embeddings instance
            rows: search rows

        Returns:
            Ranked ids and scores
        """

        return [(row["id"], row["score"]) for row in rows] if embeddings.database else rows
