"""
Image module
"""

from io import BytesIO


class ImageSerializer:
    """
    Serializes images to bytes.
    """

    def serialize(self, image):
        """
        Serializes an image as compressed binary content, using the original image's algorithm.

        Args:
            image: input PIL image

        Returns:
            image as bytes
        """

        # Create byte stream
        output = BytesIO()

        # Write image to byte stream. Images created or modified in memory don't have a format, use lossless PNG for those.
        # Only JPEG images with quantization tables support quality="keep".
        fmt = image.format if image.format else "PNG"
        kwargs = {"quality": "keep"} if fmt == "JPEG" and getattr(image, "quantization", None) else {}
        image.save(output, format=fmt, **kwargs)

        # Return byte array
        return output.getvalue()
