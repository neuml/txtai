"""
Sparse Model2Vec module tests
"""

import json
import os
import tempfile
import unittest

from unittest.mock import patch

import numpy as np

from model2vec.sparse import SparseStaticModel
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from txtai.embeddings import Embeddings
from txtai.util import SparseArray
from txtai.vectors import SparseVectorsFactory
from txtai.vectors.sparse import SparseModel2Vec


class TestSparseModel2Vec(unittest.TestCase):
    """
    SparseModel2Vec tests
    """

    @classmethod
    def setUpClass(cls):
        """
        Saves a small SparseStaticModel to a local path.
        """

        vocab = {"[UNK]": 0, "[PAD]": 1, "txtai": 2, "sparse": 3, "search": 4, "vectors": 5}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()

        cls.path = os.path.join(tempfile.gettempdir(), "sparsem2v")

        model = SparseStaticModel(csr_matrix(np.eye(len(vocab), dtype=np.float32)), tokenizer, k1=1.2, norm_coefficient=0.5, length_exponent=0.5)
        model.save_pretrained(cls.path)

    def testDetect(self):
        """
        Test a sparse Model2Vec model is detected from its configuration
        """

        self.assertEqual(SparseVectorsFactory.method({"path": self.path}), "model2vec")
        self.assertIsInstance(SparseVectorsFactory.create({"path": self.path}), SparseModel2Vec)

        # A configuration without the sparse weight parameters is not a sparse Model2Vec model
        with tempfile.TemporaryDirectory() as directory:
            with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as output:
                json.dump({"model_type": "model2vec"}, output)

            self.assertEqual(SparseVectorsFactory.method({"path": directory}), "sentence-transformers")

        # An invalid path is not a sparse Model2Vec model
        self.assertEqual(SparseVectorsFactory.method({"path": "/not/a/model"}), "sentence-transformers")

        # An explicit method is kept
        self.assertEqual(SparseVectorsFactory.method({"method": "model2vec", "path": "/not/a/model"}), "model2vec")

    def testEncode(self):
        """
        Test queries and documents are encoded with their own weights
        """

        model = SparseVectorsFactory.create({"method": "model2vec", "path": self.path})

        query = model.encode(["txtai search"], "query")
        data = model.encode(["txtai search"], "data")

        self.assertEqual(query.shape, (1, 6))
        self.assertEqual(data.shape, (1, 6))
        self.assertFalse(np.allclose(query.toarray(), data.toarray()))

    def testIndex(self):
        """
        Test indexing with sparse Model2Vec vectors
        """

        model = SparseVectorsFactory.create({"path": self.path})
        ids, dimension, batches, stream = model.index([(0, "txtai sparse vectors", None)])

        self.assertEqual(len(ids), 1)
        self.assertEqual(dimension, 6)
        self.assertEqual(batches, 1)
        self.assertIsNotNone(os.path.exists(stream))

        # Test shape of serialized embeddings
        with open(stream, "rb") as queue:
            self.assertEqual(SparseArray().load(queue).shape, (1, 6))

    def testModelArgs(self):
        """
        Test model and encode arguments are passed to the model
        """

        model = SparseVectorsFactory.create({"path": self.path, "vectors": {"max_length": 1}, "encodeargs": {"max_length": None}})
        self.assertEqual(model.model.max_length, 1)

        # Encode arguments take precedence over the model's default maximum length
        self.assertEqual(model.encode(["txtai search vectors"], "data").nnz, 3)

    def testNotInstalled(self):
        """
        Test an error is raised when model2vec's sparse model isn't available
        """

        with patch("txtai.vectors.sparse.m2v.SPARSEMODEL2VEC", False):
            with self.assertRaises(ImportError):
                SparseVectorsFactory.create({"method": "model2vec", "path": self.path})

    def testSearch(self):
        """
        Test a sparse index built with a sparse Model2Vec model
        """

        embeddings = Embeddings(sparse=self.path, content=True)
        embeddings.index(["txtai sparse vectors", "search"])

        self.assertEqual(embeddings.search("search", 1)[0]["text"], "search")
