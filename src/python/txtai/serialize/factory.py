"""
Factory module
"""

from .image import ImageSerializer
from .messagepack import MessagePack
from .pickle import Pickle


class SerializeFactory:
    """
    Methods to create data serializers.
    """

    @staticmethod
    def create(method=None, **kwargs):
        """
        Creates a new Serialize instance.

        Args:
            method: serialization method
            kwargs: additional keyword arguments to pass to serialize instance
        """

        # Image serialization
        if method == "image":
            return ImageSerializer(**kwargs)

        # Pickle serialization
        if method == "pickle":
            return Pickle(**kwargs)

        # Default serialization
        return MessagePack(**kwargs)
