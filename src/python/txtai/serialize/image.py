"""
Image module
"""

from io import BytesIO

# Conditional import
try:
    from PIL import Image as PILImage

    PIL = True
except ImportError:
    PIL = False

from .base import Serialize


class Image(Serialize):
    """
    Image serialization. Images are saved as compressed binary content, using the original image's algorithm.
    """

    def __init__(self):
        # Parent constructor
        super().__init__()

        if not PIL:
            raise ImportError("Image serialization is not available - install pillow to enable")

    def loadstream(self, stream):
        # Read image data now, the stream can be closed after this call
        image = PILImage.open(stream)
        image.load()

        return image

    def savestream(self, data, stream):
        # Images created or modified in memory don't have a format, use lossless PNG for those.
        # Only JPEG images with quantization tables support quality="keep".
        fmt = data.format if data.format else "PNG"
        kwargs = {"quality": "keep"} if fmt == "JPEG" and getattr(data, "quantization", None) else {}
        data.save(stream, format=fmt, **kwargs)

    def loadbytes(self, data):
        return PILImage.open(BytesIO(data))

    def savebytes(self, data):
        # Create byte stream
        output = BytesIO()
        self.savestream(data, output)

        # Return byte array
        return output.getvalue()
