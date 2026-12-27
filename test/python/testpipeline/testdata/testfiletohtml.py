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

    @patch.dict(os.environ, {"TIKA_JAVA": "1112444abc"})
    def testTika(self):
        """
        Test the Tika.available returns False when Java is not available
        """

        self.assertFalse(Tika.available())
