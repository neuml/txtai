"""
Sparse module tests
"""

import os
import platform
import tempfile
import unittest

from threading import Event
from unittest.mock import MagicMock, patch

import numpy as np
from scipy.sparse import csr_matrix

from txtai.scoring import ScoringFactory


class TestSparse(unittest.TestCase):
    """
    Sparse vector scoring tests.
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

        cls.data = [(uid, x, None) for uid, x in enumerate(cls.data)]

    def testBayes(self):
        """
        Test BB25 Bayesian normalization for sparse scoring
        """

        config = {
            "method": "sparse",
            "path": "sparse-encoder-testing/splade-bert-tiny-nq",
            "normalize": "bb25",
        }
        scoring = ScoringFactory.create(config)
        scoring.index((uid, {"text": text}, tags) for uid, text, tags in self.data)

        # Verify Bayesian mode flags
        self.assertTrue(scoring.isbayes())
        self.assertTrue(scoring.isnormalized())

        # Search and validate scores are calibrated probabilities in [0, 1]
        results = scoring.search("lottery ticket", 3)
        self.assertGreater(len(results), 0)
        for _, score in results:
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

        # Batch search
        results = scoring.batchsearch(["lottery ticket", "ice shelf"], 3)
        self.assertEqual(len(results), 2)
        for query_results in results:
            for _, score in query_results:
                self.assertGreaterEqual(score, 0.0)
                self.assertLessEqual(score, 1.0)

        scoring.close()

    def testBayesDict(self):
        """
        Test BB25 normalization with dict config
        """

        config = {
            "method": "sparse",
            "path": "sparse-encoder-testing/splade-bert-tiny-nq",
            "normalize": {"method": "bb25", "alpha": 2.0},
        }
        scoring = ScoringFactory.create(config)
        scoring.index((uid, {"text": text}, tags) for uid, text, tags in self.data)

        self.assertTrue(scoring.isbayes())

        results = scoring.search("lottery ticket", 3)
        self.assertGreater(len(results), 0)
        for _, score in results:
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

        scoring.close()

    def testBayesNonBayes(self):
        """
        Test that non-Bayesian string normalize values do not activate Bayesian mode
        """

        config = {
            "method": "sparse",
            "path": "sparse-encoder-testing/splade-bert-tiny-nq",
            "normalize": "default",
        }
        scoring = ScoringFactory.create(config)
        self.assertFalse(scoring.isbayes())

        # Default normalization is applied to search results
        scoring.index((uid, {"text": text}, tags) for uid, text, tags in self.data)
        uid, score = scoring.search("lottery ticket", 1)[0]
        self.assertEqual(uid, 4)
        self.assertTrue(0.0 < score <= 1.0)

        scoring.close()

    def testEmpty(self):
        """
        Test empty sparse vectors
        """

        scoring = ScoringFactory.create({"method": "sparse", "path": "sparse-encoder-testing/splade-bert-tiny-nq"})

        # Test index with no data
        scoring.index([])
        self.assertEqual(scoring.count(), 0)
        self.assertEqual(scoring.search("test"), [])

        scoring.upsert((uid, {"text": text}, tags) for uid, text, tags in self.data)
        self.assertEqual(scoring.count(), len(self.data))

    @patch("txtai.scoring.sparse.SparseVectorsFactory.create")
    def testEncodingThreadError(self, create):
        """
        Test encoding thread errors are re-raised by stop()
        """

        # Model that fails during encoding, before consuming the stream
        started = Event()

        def vectors(stream, batch, checkpoint):  # pylint: disable=unused-argument
            started.set()
            raise RuntimeError("model failed")

        create.return_value = MagicMock(vectors=vectors)

        scoring = ScoringFactory.create({"method": "sparse", "path": "sparse-encoder-testing/splade-bert-tiny-nq"})

        # Start encoding thread and queue a document so the error-path drain
        # loop has a batch to consume, then wait for the model call and stop
        scoring.start(None)
        scoring.insert([("0", "test document", None)])
        self.assertTrue(started.wait(10))

        # Encoding errors surface instead of failing silently
        with self.assertRaisesRegex(RuntimeError, "model failed"):
            scoring.stop()

        scoring.close()

    @patch("txtai.scoring.sparse.SparseVectorsFactory.create")
    def testEncodingThreadErrorLate(self, create):
        """
        Test encoding errors raised after stream() consumed the end-of-stream message
        """

        # Model that consumes the stream, then fails
        started = Event()

        def vectors(stream, batch, checkpoint):  # pylint: disable=unused-argument
            started.set()
            for _ in stream:
                pass
            raise RuntimeError("late failure")

        create.return_value = MagicMock(vectors=vectors)

        scoring = ScoringFactory.create({"method": "sparse", "path": "sparse-encoder-testing/splade-bert-tiny-nq"})

        # Start encoding thread, wait until the model call is reached, then stop
        scoring.start(None)
        self.assertTrue(started.wait(10))

        # Encoding errors surface instead of failing silently
        with self.assertRaisesRegex(RuntimeError, "late failure"):
            scoring.stop()

        scoring.close()

    def testGeneral(self):
        """
        Test general sparse vector operations
        """

        # Models cache
        models = {}

        # Test sparse scoring
        scoring = ScoringFactory.create({"method": "sparse", "path": "sparse-encoder-testing/splade-bert-tiny-nq"}, models=models)
        scoring.index((uid, {"text": text}, tags) for uid, text, tags in self.data)

        # Run search and validate correct result returned
        index, _ = scoring.search("lottery ticket", 1)[0]
        self.assertEqual(index, 4)

        # Run batch search
        index, _ = scoring.batchsearch(["lottery ticket"], 1)[0][0]
        self.assertEqual(index, 4)

        # Validate count
        self.assertEqual(scoring.count(), len(self.data))

        # Test delete
        scoring.delete([4])
        self.assertEqual(scoring.count(), len(self.data) - 1)

        # Run search after delete
        index, _ = scoring.search("lottery ticket", 1)[0]
        self.assertEqual(index, 5)

        # Sparse vectors is a normalized sparse index
        self.assertTrue(scoring.issparse() and scoring.isnormalized() and not scoring.isbayes())
        self.assertIsNone(scoring.weights("This is a test".split()))

        # Close scoring
        scoring.close()

        # Test model caching
        scoring = ScoringFactory.create({"method": "sparse", "path": "sparse-encoder-testing/splade-bert-tiny-nq"}, models=models)
        self.assertIsNotNone(scoring.model)
        scoring.close()

    @unittest.skipIf(platform.system() == "Darwin", "Torch memory sharing not supported on macOS")
    @patch("torch.cuda.device_count")
    def testGPU(self, count):
        """
        Test sparse vectors with GPU encoding
        """

        # Mock accelerator count
        count.return_value = 2

        # Test multiple gpus
        scoring = ScoringFactory.create({"method": "sparse", "path": "sparse-encoder-testing/splade-bert-tiny-nq", "gpu": "all"})
        self.assertIsNotNone(scoring)
        scoring.close()

    def testIVFFlat(self):
        """
        Test sparse vectors with IVFFlat clustering
        """

        # Expand dataset
        data = self.data * 1000

        # Test higher volume IVFFlat index with clustering
        config = {
            "method": "sparse",
            "vectormethod": "sentence-transformers",
            "path": "sparse-encoder-testing/splade-bert-tiny-nq",
            "ivfsparse": {"sample": 1.0},
        }
        scoring = ScoringFactory.create(config)
        scoring.index((uid, {"text": text}, tags) for uid, text, tags in data)

        # Generate temp file path
        index = os.path.join(tempfile.gettempdir(), "scoring")
        os.makedirs(index, exist_ok=True)

        # Save scoring instance
        scoring.save(f"{index}/scoring.sparse.index")

        # Reload scoring instance
        scoring = ScoringFactory.create(config)
        scoring.load(f"{index}/scoring.sparse.index")

        # Run search and validate correct result returned
        results = scoring.search("lottery ticket", 1)
        self.assertGreater(len(results), 0)
        scoring.close()

    @patch("txtai.scoring.sparse.SparseVectorsFactory.create")
    def testNormalizeBatch(self, create):
        """
        Test linear score normalization on a batch of sparse queries
        """

        scoring = ScoringFactory.create({"method": "sparse", "normalize": 2.0})
        model = create.return_value
        model.isnormalize = False
        values = np.arange(1, 130, dtype=np.float32)
        model.batchtransform.return_value = csr_matrix(values[:, None])
        model.dot.side_effect = lambda a, b: (a @ b.T).toarray().tolist()
        hits = [[(i, 4.0)] if i % 3 else [] for i in range(len(values))]
        scoring.ann = MagicMock()
        scoring.ann.search.return_value = hits

        results = scoring.batchsearch([str(i) for i in range(len(values))])
        expected = [[(i, 4.0 / max(value**2 / 2.0, 4.0))] if hits[i] else [] for i, value in enumerate(values.tolist())]
        self.assertEqual(results, expected)
        self.assertLess(max(args[0].shape[0] for args, _ in model.dot.call_args_list), len(values))

    @patch("txtai.scoring.sparse.SparseVectorsFactory.create")
    def testRollback(self, create):
        """
        Test that rollback discards pending data
        """

        def vectors(stream, batch, checkpoint):  # pylint: disable=unused-argument
            data = [text for _, text, _ in stream]
            if "error" in data:
                raise RuntimeError("model failed")

            return None, 2, csr_matrix(np.ones((len(data), 2), dtype=np.float32))

        create.return_value = MagicMock(vectors=vectors)

        scoring = ScoringFactory.create({"method": "sparse", "path": "sparse-encoder-testing/splade-bert-tiny-nq"})
        scoring.index([(0, "test document", None)])

        for text in ["test document", "error"]:
            scoring.insert([(1, text, None)])
            scoring.rollback([1])

            # No pending data to add
            scoring.upsert()
            self.assertEqual(scoring.count(), 1)

        scoring.close()

    def testZvecSparse(self):
        """
        Test sparse vectors with a zvec backend
        """

        # Sparse vectors stored in a zvec index
        config = {"method": "sparse", "path": "sparse-encoder-testing/splade-bert-tiny-nq", "backend": "zvecsparse"}
        scoring = ScoringFactory.create(config)
        scoring.index((uid, {"text": text}, tags) for uid, text, tags in self.data)

        # Run search and validate correct result returned
        index, _ = scoring.search("lottery ticket", 1)[0]
        self.assertEqual(index, 4)

        # Validate count
        self.assertEqual(scoring.count(), len(self.data))

        # Generate temp file path
        index = os.path.join(tempfile.gettempdir(), "scoring")
        os.makedirs(index, exist_ok=True)

        # Save scoring instance
        scoring.save(f"{index}/scoring.zvecsparse.index")

        # Reload scoring instance
        scoring = ScoringFactory.create(config)
        scoring.load(f"{index}/scoring.zvecsparse.index")

        # Run search and validate correct result returned
        index, _ = scoring.search("lottery ticket", 1)[0]
        self.assertEqual(index, 4)

        # Test delete
        scoring.delete([4])
        self.assertEqual(scoring.count(), len(self.data) - 1)

        # Run search after delete
        index, _ = scoring.search("lottery ticket", 1)[0]
        self.assertEqual(index, 5)

        # Close scoring
        scoring.close()
