"""
Caption module tests
"""

import unittest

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
