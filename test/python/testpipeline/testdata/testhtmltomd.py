"""
HTMLToMarkdown module tests
"""

import unittest

from txtai.pipeline.data.htmltomd import HTMLToMarkdown


class TestHTMLToMarkdown(unittest.TestCase):
    """
    HTML to Markdown tests.
    """

    @classmethod
    def setUpClass(cls):
        cls.pipeline = HTMLToMarkdown()

    def article(self, text):
        """
        Runs the pipeline on text wrapped in an article paragraph.
        """

        return self.pipeline(f"<html><body><article><p>{text}</p></article></body></html>").strip()

    def testInlineFormattingBeforePunctuation(self):
        """
        Punctuation directly after inline formatting stays attached to it
        """

        self.assertEqual(self.article("Use <b>bold</b>, then text."), "Use **bold**, then text.")
        self.assertEqual(self.article("Use <i>italics</i>."), "Use *italics*.")
        self.assertEqual(self.article("Run <code>pip install</code>, then reload."), "Run `pip install`, then reload.")
        self.assertEqual(
            self.article('See the <a href="https://example.com">docs</a>.'), "See the [docs](https://example.com)."
        )

    def testInlineFormattingKeepsWordSpacing(self):
        """
        Whitespace around inline formatting is neither added nor dropped
        """

        self.assertEqual(self.article("word <b>bold</b> next"), "word **bold** next")
        self.assertEqual(self.article("<b>bold</b> and <i>italics</i>"), "**bold** and *italics*")
        self.assertEqual(self.article("Keep <b>bold </b>spacing."), "Keep **bold** spacing.")

    def testBodyFormattingSpacing(self):
        """
        Body text without an article section keeps the same inline spacing
        """

        self.assertEqual(
            self.pipeline("<html><body><p>Use <b>bold</b>, then text.</p></body></html>"), "Use **bold**, then text."
        )

    def testStructure(self):
        """
        Headings, paragraphs and lists keep their formatting
        """

        html = "<html><body><article><h2>Title</h2><p>Text</p><ul><li>One</li><li>Two</li></ul></article></body></html>"
        self.assertEqual(self.pipeline(html).strip(), "## Title\nText\n\n- One\n- Two")
        self.assertEqual(
            self.pipeline("<html><body><article><p>Alpha</p><p>Beta</p></article></body></html>").strip(),
            "Alpha\n\nBeta",
        )
