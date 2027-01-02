"""
Objects module tests
"""

import os
import tempfile
import unittest

from unittest.mock import patch

from PIL import Image

from txtai.pipeline import Objects

# pylint: disable=C0411
from utils import Utils


class TestObjects(unittest.TestCase):
    """
    Object detection tests.
    """

    def testClassification(self):
        """
        Test object detection using an image classification model
        """

        objects = Objects(classification=True, threshold=0.3)
        self.assertEqual(objects(Utils.PATH + "/books.jpg")[0][0], "library")

    def testDetection(self):
        """
        Test object detection using an object detection model
        """

        objects = Objects()
        self.assertEqual(objects(Utils.PATH + "/books.jpg")[0][0], "book")

    def testFlatten(self):
        """
        Test object detection using an object detection model, flatten to return only objects
        """

        objects = Objects()
        self.assertEqual(objects(Utils.PATH + "/books.jpg", flatten=True)[0], "book")

    def testClose(self):
        """
        Test that image paths opened by the pipeline are closed, caller supplied images are not
        """

        objects = Objects.__new__(Objects)
        objects.classification = False
        objects.threshold = 0.5
        objects.pipeline = lambda values, threshold=None, num_workers=0: [[{"label": "book", "score": 0.9}] for _ in values]

        opened, original = [], Image.open

        def track(*args, **kwargs):
            img = original(*args, **kwargs)
            opened.append(img)
            return img

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "image.png")
            Image.new("RGB", (16, 16), (255, 0, 0)).save(path)

            caller = original(path)
            with patch("txtai.pipeline.image.objects.Image.open", side_effect=track):
                results = objects([path, path, caller])

            self.assertEqual(results, [[("book", 0.9)], [("book", 0.9)], [("book", 0.9)]])
            self.assertEqual(len(opened), 2)
            self.assertTrue(all(img.fp is None or img.fp.closed for img in opened))
            self.assertFalse(caller.fp.closed)
            caller.close()
