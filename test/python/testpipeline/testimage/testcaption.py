"""
Caption module tests
"""

import os
import tempfile
import unittest

from unittest.mock import MagicMock, patch

from PIL import Image

from transformers import AutoModelForImageTextToText, AutoImageProcessor, AutoTokenizer, ViTImageProcessor
from txtai.pipeline import Caption

# pylint: disable=C0411
from utils import Utils


class TestCaption(unittest.TestCase):
    """
    Caption tests.
    """

    def testCaption(self):
        """
        Test captions
        """

        caption = Caption()
        self.assertEqual(caption(Image.open(Utils.PATH + "/books.jpg")), "a book shelf filled with books and a stack of books")

        # Load passing models directly
        path = "ydshieh/vit-gpt2-coco-en"
        model = AutoModelForImageTextToText.from_pretrained(path)
        tokenizer = AutoTokenizer.from_pretrained(path)
        processor = AutoImageProcessor.from_pretrained(path)

        caption = Caption((model, tokenizer, processor))
        self.assertEqual(caption(Image.open(Utils.PATH + "/books.jpg")), "a book shelf filled with books and a stack of books")

    def testModes(self):
        """
        Test captions for images that aren't RGB, such as images with an alpha channel
        """

        path = "hf-tiny-model-private/tiny-random-VisionEncoderDecoderModel-vit-gpt2"
        model = AutoModelForImageTextToText.from_pretrained(path)
        tokenizer = AutoTokenizer.from_pretrained(path)
        processor = ViTImageProcessor.from_pretrained(path)

        caption = Caption((model, tokenizer, processor))

        image = Image.new("RGB", (64, 64), (200, 30, 30))
        for mode in ["RGBA", "LA", "CMYK"]:
            converted = image.convert(mode)
            self.assertEqual(caption(converted), caption(converted.convert("RGB")))

    def testClose(self):
        """
        Test that image paths opened by the pipeline are closed
        """

        caption = Caption.__new__(Caption)
        caption.device = "cpu"
        caption.processor = MagicMock(return_value=MagicMock())
        caption.model = MagicMock()
        caption.tokenizer = MagicMock()
        caption.tokenizer.batch_decode.return_value = ["a caption"]

        opened, original = [], Image.open

        def track(*args, **kwargs):
            img = original(*args, **kwargs)
            close = img.close
            img.close = lambda: (opened.append(img), close())
            return img

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "image.png")
            Image.new("RGB", (16, 16), (255, 0, 0)).save(path)

            with patch("txtai.pipeline.image.caption.Image.open", side_effect=track):
                captions = caption([path, path])

            self.assertEqual(captions, ["a caption", "a caption"])
            self.assertEqual(len(opened), 2)
