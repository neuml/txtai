"""
Sparse Model2Vec module
"""

import json

# Conditional import
try:
    from model2vec.sparse import SparseStaticModel

    SPARSEMODEL2VEC = True
except ImportError:
    SPARSEMODEL2VEC = False

from ...util import Download, DownloadError
from .base import SparseVectors


class SparseModel2Vec(SparseVectors):
    """
    Builds sparse vectors using a Model2Vec SparseStaticModel.
    """

    @staticmethod
    def ismodel(path):
        """
        Checks if path is a sparse Model2Vec model. A sparse model's configuration has the parameters of its
        query and document weights, which SparseStaticModel requires to load it.

        Args:
            path: input path

        Returns:
            True if this is a sparse Model2Vec model, False otherwise
        """

        try:
            # Download file and parse JSON
            path = Download()(path, "config.json")
            if path:
                with open(path, encoding="utf-8") as f:
                    config = json.load(f)
                    return all(key in config for key in ("k1", "norm_coefficient", "length_exponent"))

        # Ignore invalid repo/directory and when HF Hub is not available
        except (DownloadError, ImportError):
            pass

        return False

    def __init__(self, config, scoring, models):
        # Check before parent constructor since it calls loadmodel
        if not SPARSEMODEL2VEC:
            raise ImportError('Sparse Model2Vec is not available - install "vectors" extra to enable')

        super().__init__(config, scoring, models)

    def loadmodel(self, path):
        # Additional model arguments
        modelargs = self.config.get("vectors", {})

        return SparseStaticModel.from_pretrained(path, **modelargs)

    def encode(self, data, category=None):
        # Additional encode arguments
        encodeargs = self.config.get("encodeargs", {})

        # Queries and documents are weighted differently
        encode = self.model.encode_query if category == "query" else self.model.encode_document

        # Encode data as a SciPy CSR Matrix
        return encode(data, **encodeargs)
