"""
FileToHTML module tests
"""

import os
import unittest

from unittest.mock import patch

from txtai.pipeline.data.filetohtml import LiteParse, Tika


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

    @patch("txtai.pipeline.data.filetohtml.LITEPARSE", True)
    @patch("txtai.pipeline.data.filetohtml.liteparse", create=True)
    @patch.object(LiteParse, "ishtml", return_value=False)
    def testLiteParse(self, ishtml, liteparse):
        """
        Test LiteParse escapes text that looks like markup
        """

        liteparse.LiteParse.return_value.parse.return_value.text = "Array<string> & <T>"

        self.assertTrue("Array&lt;string&gt; &amp; &lt;T&gt;" in LiteParse()("file.pdf"))
