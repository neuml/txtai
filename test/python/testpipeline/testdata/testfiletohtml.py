"""
FileToHTML module tests
"""

import os
import unittest

from unittest.mock import patch

from txtai.pipeline.data.filetohtml import FileToHTML, LiteParse, Tika


class TestFileToHTML(unittest.TestCase):
    """
    FileToHTML tests.
    """

    @patch("txtai.pipeline.data.filetohtml.LITEPARSE", True)
    @patch("txtai.pipeline.data.filetohtml.liteparse", create=True)
    @patch.object(LiteParse, "ishtml", return_value=False)
    def testLiteParse(self, _, liteparse):
        """
        Test LiteParse escapes text that looks like markup
        """

        liteparse.LiteParse.return_value.parse.return_value.text = "Array<string> & <T>"

        self.assertTrue("Array&lt;string&gt; &amp; &lt;T&gt;" in LiteParse()("file.pdf"))

        # List input
        self.assertEqual(FileToHTML("liteparse")(["file.pdf"]), [LiteParse()("file.pdf")])

    @patch("txtai.pipeline.data.filetohtml.LITEPARSE", True)
    @patch("txtai.pipeline.data.filetohtml.liteparse", create=True)
    @patch.object(LiteParse, "ishtml", return_value=False)
    def testLiteParseTableBreak(self, _, liteparse):
        """
        Test LiteParse keeps a line break in a Markdown table cell instead of escaping it as text
        """

        liteparse.LiteParse.return_value.parse.return_value.text = "| a | b |\n| --- | --- |\n| one<br>two | <tag> |"

        output = LiteParse()("file.pdf")
        self.assertIn("| one two | &lt;tag&gt; |", output)
        self.assertNotIn("&lt;br&gt;", output)

    @patch.dict(os.environ, {"TIKA_JAVA": "1112444abc"})
    def testTika(self):
        """
        Test the Tika.available returns False when Java is not available
        """

        self.assertFalse(Tika.available())
