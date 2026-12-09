"""
Torch multi-vector tests
"""

import os
import tempfile
import unittest

import numpy as np
import torch

from txtai import Embeddings
from txtai.multivector import Torch


class TestMultiVectorTorch(unittest.TestCase):
    """
    Torch multi-vector tests.
    """

    data = ["virus cases", "collapsed ice shelf", "lottery ticket", "bear attack"]

    def testCandidateLists(self):
        """
        Test repeated, unsorted and single candidate lists
        """

        with self.embeddings("numpy", False) as reference, self.embeddings("torch", False) as embeddings:
            for index in [reference, embeddings]:
                index.index(list(enumerate(self.data)))
            for ids in [[2, 0, 2, 1], [3, 1, 0, 2], [1]]:
                expected = reference.multivector.score("virus", ids)
                actual = embeddings.multivector.score("virus", ids)
                self.assertEqual([uid for uid, _ in actual], [uid for uid, _ in expected])
                self.assertResults(actual, expected)
            queries = reference.multivector.encoder.encode(["virus"], "query")
            torch.testing.assert_close(
                embeddings.multivector.unpack([2, 0, 2, 1], queries), reference.multivector.unpack([2, 0, 2, 1], queries), rtol=0, atol=1e-5
            )

    def testCandidateRows(self):
        """
        Test very different document lengths and scoring after deletion
        """

        with self.embeddings("numpy", False) as reference, self.embeddings("torch", False) as embeddings:
            documents = [(0, "ice"), (1, "virus cases " * 100), (2, self.data[3])]
            for index in [reference, embeddings]:
                index.index(documents)
            for deleted in [[], [1]]:
                for index in [reference, embeddings]:
                    index.delete(deleted)
                self.assertResults(embeddings.multivector.score("virus", [2, 0, 1]), reference.multivector.score("virus", [2, 0, 1]))
                self.assertEqual([uid for uid, _ in embeddings.multivector.score("virus", [1])], [] if deleted else [1])
                self.assertResults(embeddings.multivector.search("ice"), reference.multivector.search("ice"))

    def testCandidateScoreBatches(self):
        """
        Test candidate scoring across the inherited batch boundary
        """

        with self.embeddings("numpy", False) as reference, self.embeddings("torch", False) as embeddings:
            count = 2 * Torch.batchsize + 1
            documents = [(i, self.data[i % len(self.data)]) for i in range(count)]
            for index in [reference, embeddings]:
                index.index(documents)
            for limit in [None, 0, 1, 10, 128, count + 1]:
                expected = reference.multivector.score("virus", range(count), limit)
                actual = embeddings.multivector.score("virus", range(count), limit)
                self.assertEqual([uid for uid, _ in actual], [uid for uid, _ in expected])
                self.assertResults(actual, expected)

    def testCandidateScoreTies(self):
        """
        Test identical documents tied across batches at the result cutoff
        """

        with self.embeddings("numpy", False) as reference, self.embeddings("torch", False) as embeddings:
            documents = [(i, "virus cases") for i in range(257)]
            for index in [reference, embeddings]:
                index.index(documents)
            for limit in [1, 4, 128, 129]:
                expected = reference.multivector.score("virus", range(257), limit)
                actual = embeddings.multivector.score("virus", range(257), limit)
                self.assertEqual([uid for uid, _ in actual], [uid for uid, _ in expected])
                self.assertResults(actual, expected)

    def testDevice(self):
        """
        Test CPU storage dtypes and encoder device policy
        """

        with self.embeddings("torch") as embeddings:
            embeddings.index(self.data)
            store = embeddings.multivector
            self.assertIsInstance(store, Torch)
            self.assertEqual(store.tokens.device, store.encoder.device)
            self.assertEqual(store.scales.device, store.encoder.device)
            self.assertEqual(store.tokens.dtype, torch.int8)
            self.assertEqual(store.scales.dtype, torch.float16)
            self.assertIsInstance(store.offsets, np.ndarray)
            self.assertEqual(store.offsets.dtype, np.int64)

    def testEmpty(self):
        """
        Test empty stores and non-text slots before the first text batch
        """

        with self.embeddings("numpy") as reference, self.embeddings("torch") as embeddings:
            for index in [reference, embeddings]:
                index.index([("a", {"object": 12}), ("b", {"object": 34})])
                self.assertEqual(index.multivector.search("virus"), [])
                self.assertEqual(index.multivector.batchsearch([]), [])
                self.assertEqual(index.multivector.score("virus", []), [])
                self.assertEqual(index.multivector.score("virus", ["a", "missing"]), [])
                index.upsert([("c", self.data[0])])
            self.assertResults(embeddings.multivector.search("virus"), reference.multivector.search("virus"))
            np.testing.assert_array_equal(embeddings.multivector.offsets, reference.multivector.offsets)

    def testFiles(self):
        """
        Test backend switching with mutation after either file direction
        """

        # Copy testMultiVectorCloud's TemporaryDirectory-before-index close order
        for content in [True, False]:
            for source, target in [("numpy", "torch"), ("torch", "numpy")]:
                with tempfile.TemporaryDirectory() as directory, self.embeddings(source, content) as reference, self.embeddings(
                    target, content
                ) as embeddings:
                    reference.index(list(enumerate(self.data)))
                    reference.save(directory)
                    original = os.path.join(directory, "multivector")
                    reference.multivector.save(original + ".copy")
                    embeddings.load(directory, config={"multivector": {"backend": target, "path": "neuml/colbert-bert-tiny", "gpu": False}})
                    embeddings.multivector.save(original + ".other")
                    with open(original + ".copy", "rb") as left, open(original + ".other", "rb") as right:
                        self.assertEqual(left.read(), right.read())
                    embeddings.save(os.path.join(directory, "target"))
                    embeddings.load(os.path.join(directory, "target"))
                    for index in [reference, embeddings]:
                        index.upsert([(0, self.data[3]), (4, self.data[0])])
                        index.delete([1, 1])
                    ids = [str(x) if content else x for x in [0, 2, 3, 4]]
                    self.assertResults(embeddings.multivector.score("virus", ids), reference.multivector.score("virus", ids))
                    self.assertResults(embeddings.multivector.search("bear"), reference.multivector.search("bear"))
                    np.testing.assert_array_equal(embeddings.multivector.offsets, reference.multivector.offsets)

    def testParity(self):
        """
        Test candidate scoring and bounded batches with custom columns
        """

        for content in [True, False]:
            with self.embeddings("numpy", content, columns={"text": "body"}, batch=1) as reference, self.embeddings(
                "torch", content, columns={"text": "body"}, batch=1
            ) as embeddings:
                documents = [(i, {"body": text}) for i, text in enumerate(self.data + [self.data[0], "", ["ice", "shelf"]])]
                documents += [(7, {"object": 123}), (8, {"object": 456})]
                for index in [reference, embeddings]:
                    index.index(documents)
                    index.multivector.batchsize = 2
                    index.delete([1, 1])
                    index.upsert([(2, {"body": self.data[0]})])
                ids = [str(x) if content else x for x in range(9)]
                for query in ["virus", "ice shelf"]:
                    for limit in [None, 0, 1, 3, 20]:
                        self.assertResults(embeddings.multivector.score(query, ids, limit), reference.multivector.score(query, ids, limit))
                        self.assertResults(embeddings.multivector.search(query, limit), reference.multivector.search(query, limit))
                for actual, expected in zip(
                    embeddings.multivector.batchsearch(["virus", "ice shelf"], 3), reference.multivector.batchsearch(["virus", "ice shelf"], 3)
                ):
                    self.assertResults(actual, expected)
                self.assertEqual(embeddings.multivector.batchsearch([]), [])
                np.testing.assert_array_equal(embeddings.multivector.tokens.numpy(), reference.multivector.tokens)
                np.testing.assert_array_equal(embeddings.multivector.scales.numpy(), reference.multivector.scales)

    def assertResults(self, actual, expected):
        """
        Compares scores and accepts reordered ids tied at the cutoff.
        """

        self.assertEqual(len(actual), len(expected))
        np.testing.assert_allclose([s for _, s in actual], [s for _, s in expected], rtol=0, atol=1e-5)
        left, right = dict(actual), dict(expected)
        for uid in left.keys() & right.keys():
            self.assertAlmostEqual(left[uid], right[uid], delta=1e-5)
        for scores, other in [(left, right), (right, left)]:
            self.assertTrue(all(abs(scores[uid] - expected[-1][1]) <= 1e-5 for uid in scores.keys() - other.keys()))

    def embeddings(self, backend, content=True, **kwargs):
        """
        Creates a component-only index using the selected backend on CPU.
        """

        return Embeddings(content=content, multivector={"backend": backend, "path": "neuml/colbert-bert-tiny", "gpu": False}, **kwargs)
