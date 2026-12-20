"""
ImageEncoder module
"""

from io import BytesIO

# Conditional import
try:
    from PIL import Image

    PIL = True
except ImportError:
    PIL = False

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

    def encode(self, obj):
        # Create byte stream
        output = BytesIO()

        # Write image to byte stream. Images created or modified in memory don't have a format, use lossless PNG for those.
        # Only JPEG images with quantization tables support quality="keep".
        fmt = obj.format if obj.format else "PNG"
        kwargs = {"quality": "keep"} if fmt == "JPEG" and getattr(obj, "quantization", None) else {}
        obj.save(output, format=fmt, **kwargs)

        # Return byte array
        return output.getvalue()

    def decode(self, data):
        # Return a PIL image
        return Image.open(BytesIO(data)) if data else None
