"""
Factory module
"""

from ...util import Resolver

from ..base import Vectors
from .m2v import SparseModel2Vec
from .sbert import SparseSTVectors


class SparseVectorsFactory:
    """
    Methods to create sparse vector models.
    """

    @staticmethod
    def create(config, models=None):
        """
        Create a Vectors model instance.

        Args:
            config: vector configuration
            models: models cache

        Returns:
            Vectors
        """

        # Get vector method
        method = SparseVectorsFactory.method(config)

        # Model2Vec vectors
        if method == "model2vec":
            return SparseModel2Vec(config, None, models)

        # Sentence Transformers vectors
        if method == "sentence-transformers":
            return SparseSTVectors(config, None, models) if config and config.get("path") else None

        # Resolve custom method
        return SparseVectorsFactory.resolve(method, config, models) if method else None

    @staticmethod
    def method(config):
        """
        Get or derive the vector method.

        Args:
            config: vector configuration

        Returns:
            vector method
        """

        # Determine vector method
        method = config.get("method")
        path = config.get("path")

        # Infer method from path, if blank
        if not method:
            method = "model2vec" if path and SparseModel2Vec.ismodel(path) else "sentence-transformers"

        return method

    @staticmethod
    def resolve(backend, config, models):
        """
        Attempt to resolve a custom backend.

        Args:
            backend: backend class
            config: vector configuration
            models: models cache

        Returns:
            Vectors
        """

        try:
            return Resolver()(backend, Vectors)(config, None, models)
        except Exception as e:
            raise ImportError(f"Unable to resolve sparse vectors backend: '{backend}'") from e
