"""
Test encoding/decoding database objects
"""

import glob
import os
import unittest
import tempfile

from unittest.mock import patch

from io import BytesIO

import numpy as np

from PIL import Image

from txtai.database import ImageEncoder
from txtai.embeddings import Embeddings

# pylint: disable=C0411
from utils import Utils


class TestEncoder(unittest.TestCase):
    """
    Encoder tests.
    """

    @classmethod
    def setUpClass(cls):
        """
        Initialize test data.
        """

        cls.data = []
        for path in glob.glob(Utils.PATH + "/*jpg"):
            cls.data.append((path, {"object": Image.open(path)}, None))

        # Create embeddings model, backed by sentence-transformers & transformers
        cls.embeddings = Embeddings(
            {"method": "sentence-transformers", "path": "sentence-transformers/clip-ViT-B-32", "content": True, "objects": "image"}
        )

    @classmethod
    def tearDownClass(cls):
        """
        Cleanup data.
        """

        if cls.embeddings:
            cls.embeddings.close()

    def testDefault(self):
        """
        Test an index with default encoder
        """

        try:
            # Set default encoder
            self.embeddings.config["objects"] = True

            # Test all database providers
            for content in ["duckdb", "sqlite"]:
                self.embeddings.config["content"] = content

                data = [(0, {"object": bytearray([1, 2, 3]), "text": "default test"}, None)]

                # Create an index
                self.embeddings.index(data)

                result = self.embeddings.search("select object from txtai limit 1")[0]

                self.assertEqual(result["object"].getvalue(), bytearray([1, 2, 3]))
        finally:
            self.embeddings.config["objects"] = "image"
            self.embeddings.config["content"] = True

    def testImageNoFormat(self):
        """
        Test an index with image encoder and an image that has no format
        """

        # Image created in memory has no format
        image = Image.new("RGB", (8, 8), (255, 0, 0))

        embeddings = Embeddings(method="external", transform=lambda x: np.ones((len(x), 3), dtype=np.float32), content=True, objects="image")
        embeddings.index([(0, {"object": image, "text": "red image"}, None)])

        result = embeddings.search("select object from txtai limit 1")[0]

        self.assertEqual(result["object"].format, "PNG")
        self.assertEqual(result["object"].getpixel((0, 0)), (255, 0, 0))

        embeddings.close()

    def testImages(self):
        """
        Test an index with image encoder
        """

        # Create an index for the list of images
        self.embeddings.index(self.data)

        result = self.embeddings.search("select id, object from txtai where similar('universe') limit 1")[0]

        self.assertTrue(result["id"].endswith("stars.jpg"))
        self.assertTrue(isinstance(result["object"], Image.Image))

    def testImageWebP(self):
        """
        Test encoding WebP and JPEG images with and without quantization tables
        """

        encoder = ImageEncoder()

        # WebP images reject quality="keep" because Pillow expects an integer quality value
        buffer = BytesIO()
        Image.new("RGB", (8, 8), (10, 20, 30)).save(buffer, format="WEBP")
        buffer.seek(0)
        image = Image.open(buffer)

        decoded = encoder.decode(encoder.encode(image))
        self.assertEqual(decoded.format, "WEBP")
        self.assertEqual(decoded.size, (8, 8))

        # Quantized JPEG images keep their quantization tables
        buffer = BytesIO()
        Image.new("RGB", (8, 8), (10, 20, 30)).save(buffer, format="JPEG", quality=85)
        buffer.seek(0)
        jpeg = Image.open(buffer)

        decoded = encoder.decode(encoder.encode(jpeg))
        self.assertEqual(decoded.format, "JPEG")
        self.assertEqual(decoded.quantization, jpeg.quantization)

        # In-memory images marked as JPEG without quantization tables still encode cleanly
        unquantized = Image.new("RGB", (8, 8), (10, 20, 30))
        unquantized.format = "JPEG"

        decoded = encoder.decode(encoder.encode(unquantized))
        self.assertEqual(decoded.format, "JPEG")
        self.assertEqual(decoded.size, (8, 8))

    def testInvalid(self):
        """
        Test an invalid encoder
        """

        try:
            with self.assertRaises(ImportError):
                # Set invalid encoder
                self.embeddings.config["objects"] = "pprint.pprint"
                data = [(0, {"object": [1, 2, 3, 4, 5], "text": "default test"}, None)]

                # Create an index
                self.embeddings.index(data)
        finally:
            self.embeddings.config["objects"] = "image"

    @patch.dict(os.environ, {"ALLOW_PICKLE": "True"})
    def testPickle(self):
        """
        Test an index with pickle encoder
        """

        try:
            # Set pickle encoder
            self.embeddings.config["objects"] = "pickle"
            data = [(0, {"object": [1, 2, 3, 4, 5], "text": "default test"}, None)]

            # Create an index
            self.embeddings.index(data)

            result = self.embeddings.search("select object from txtai limit 1")[0]

            self.assertEqual(result["object"], [1, 2, 3, 4, 5])
        finally:
            self.embeddings.config["objects"] = "image"

    def testReindex(self):
        """
        Test reindex with objects
        """

        # Create an index for the list of images
        self.embeddings.index(self.data)

        # Reindex images
        self.embeddings.reindex({"method": "sentence-transformers", "path": "sentence-transformers/clip-ViT-B-32"})

        result = self.embeddings.search("select id, object from txtai where similar('universe') limit 1")[0]

        self.assertTrue(result["id"].endswith("stars.jpg"))
        self.assertTrue(isinstance(result["object"], Image.Image))

    def testReindexFunction(self):
        """
        Test reindex with objects and a function
        """

        try:
            # Streaming function that loads images on the fly
            def prepare(documents):
                for uid, data, tags in documents:
                    yield (uid, Image.open(data), tags)

            # Create an index for the list of images
            self.embeddings.index(self.data)

            # Set default encoder and use function to load images
            self.embeddings.config["objects"] = True

            # Save and load index to force default encoder
            index = os.path.join(tempfile.gettempdir(), "objects")
            self.embeddings.save(index)
            self.embeddings.load(index)

            # Reindex images
            self.embeddings.reindex({"method": "sentence-transformers", "path": "sentence-transformers/clip-ViT-B-32"}, function=prepare)

            result = self.embeddings.search("select id, object from txtai where similar('universe') limit 1")[0]

            self.assertTrue(result["id"].endswith("stars.jpg"))
            self.assertTrue(isinstance(result["object"], BytesIO))
        finally:
            self.embeddings.config["objects"] = "image"

    @patch.dict(os.environ, {"ALLOW_PICKLE": "True"})
    def testSerializeFalsyObject(self):
        """
        Test serialize encoders with text rows that have an empty or array object
        """

        for method in ["messagepack", "pickle"]:
            embeddings = Embeddings(method="external", transform=lambda x: np.ones((len(x), 3), dtype=np.float32), content=True, objects=method)
            embeddings.index([(0, {"object": [], "text": "empty list"}, None), (1, {"object": 0, "text": "zero"}, None)])

            result = embeddings.search("select id, object from txtai order by id")

            self.assertEqual(result, [{"id": "0", "object": []}, {"id": "1", "object": 0}])

            embeddings.close()

        # NumPy arrays don't have a single truth value
        embeddings = Embeddings(method="external", transform=lambda x: np.ones((len(x), 3), dtype=np.float32), content=True, objects="pickle")
        embeddings.index([(0, {"object": np.array([1, 2, 3]), "text": "array"}, None)])

        result = embeddings.search("select object from txtai limit 1")[0]

        self.assertEqual(result["object"].tolist(), [1, 2, 3])

        embeddings.close()

    @patch.dict(os.environ, {"ALLOW_PICKLE": "True"})
    def testSerializeNoObject(self):
        """
        Test serialize encoders with rows that have no object
        """

        for method in ["messagepack", "pickle"]:
            embeddings = Embeddings(method="external", transform=lambda x: np.ones((len(x), 3), dtype=np.float32), content=True, objects=method)
            embeddings.index([(0, {"object": [1, 2, 3], "text": "object row"}, None), (1, "text row")])

            result = embeddings.search("select id, object from txtai order by id")

            self.assertEqual(result, [{"id": "0", "object": [1, 2, 3]}, {"id": "1", "object": None}])

            embeddings.close()
