"""
ImageEncoder module
"""

# Conditional import
try:
    import PIL
except ImportError:
    PIL = None

from ...serialize import SerializeFactory
from .base import Encoder


class ImageEncoder(Encoder):
    """
    Encodes and decodes Image objects as compressed binary content, using the original image's algorithm.
    """

    def __init__(self):
        """
        Creates a new ImageEncoder.
        """

        if not PIL:
            raise ImportError('ImageEncoder is not available - install "database" extra to enable')

        # Image serializer
        self.serializer = SerializeFactory.create("image")

    def encode(self, obj):
        return self.serializer.savebytes(obj)

    def decode(self, data):
        # Return a PIL image
        return self.serializer.loadbytes(data) if data else None
