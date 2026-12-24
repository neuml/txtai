"""
Serialize module tests
"""

import os
import tempfile
import unittest

from unittest.mock import patch

from PIL import Image

from txtai.serialize import ImageSerializer, Serialize, SerializeFactory


class TestSerialize(unittest.TestCase):
    """
    Serialize tests.
    """

    def testImage(self):
        """
        Test image serialization
        """

        serializer = ImageSerializer()

        # Images created in memory don't have a format and are saved as PNG
        image = Image.new("RGB", (8, 8), (10, 20, 30))
        result = serializer.loadbytes(serializer.savebytes(image))
        self.assertEqual(result.format, "PNG")
        self.assertEqual(result.tobytes(), image.tobytes())

        # Other images keep their format
        with tempfile.TemporaryDirectory() as directory:
            for fmt in ["JPEG", "WEBP"]:
                path = os.path.join(directory, "image")
                image.save(path, format=fmt)

                result = serializer.load(path)
                self.assertEqual(result.format, fmt)

                serializer.save(result, path)
                self.assertEqual(serializer.load(path).format, fmt)

    def testMessagePack(self):
        """
        Test MessagePack encoder
        """

        serializer = SerializeFactory.create()
        self.assertEqual(serializer.loadbytes(serializer.savebytes("test")), "test")

    def testNotImplemented(self):
        """
        Test exceptions for non-implemented methods
        """

        serialize = Serialize()

        self.assertRaises(NotImplementedError, serialize.loadstream, None)
        self.assertRaises(NotImplementedError, serialize.savestream, None, None)
        self.assertRaises(NotImplementedError, serialize.loadbytes, None)
        self.assertRaises(NotImplementedError, serialize.savebytes, None)

    def testPickleDisabled(self):
        """
        Test disabled pickle serialization
        """

        # Validate an error is raised
        with self.assertRaises(ValueError):
            serializer = SerializeFactory.create("pickle", allowpickle=True)
            data = serializer.savebytes("Test")

            serializer = SerializeFactory.create("pickle")
            serializer.loadbytes(data)

    @patch.dict(os.environ, {"ALLOW_PICKLE": "True"})
    def testPickleEnabled(self):
        """
        Test enabled pickle serialization
        """

        # Validate a warning is raised
        with self.assertWarns(RuntimeWarning):
            serializer = SerializeFactory.create("pickle")
            data = serializer.savebytes("Test")
            serializer.loadbytes(data)
