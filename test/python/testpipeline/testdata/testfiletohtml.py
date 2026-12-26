"""
FileToHTML module tests
"""

import os
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from txtai.pipeline.data import filetohtml
from txtai.pipeline.data.filetohtml import LiteParse, Tika
from txtai.pipeline.data.htmltomd import HTMLToMarkdown


class TestFileToHTML(unittest.TestCase):
    """
    FileToHTML tests.
    """

    @patch.dict(os.environ, {"TIKA_JAVA": "1112444abc"})
    def testTika(self):
        """
        Test the Tika.available returns False when Java is not available
        """

        self.assertFalse(Tika.available())

    @patch.object(filetohtml, "LITEPARSE", True)
    @patch.object(filetohtml, "liteparse", create=True)
    def testLiteParse(self, module):
        """
        Test LiteParse keeps Markdown text that looks like markup as text
        """

        text = "Use Array<string> or <T> for generics.\n\nCompare x < y & y > z.\n\n-----\n\nContact <admin>@example.com."
        module.LiteParse.return_value.parse.return_value.text = text

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "document.pdf"
            path.write_bytes(b"%PDF-1.4")

            html = LiteParse()(str(path))

        # Check markup characters are escaped and pages are split
        self.assertTrue("Array&lt;string&gt; or &lt;T&gt;" in html)
        self.assertEqual(html.count("<div class='page'>"), 2)

        # Check text that looks like markup survives HTML to Markdown conversion
        markdown = HTMLToMarkdown()(html)
        for expected in ["Array<string> or <T> for generics.", "Compare x < y & y > z.", "Contact <admin>@example.com."]:
            self.assertTrue(expected in markdown)
