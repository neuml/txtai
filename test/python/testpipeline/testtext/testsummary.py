"""
Summary module tests
"""

import unittest

from unittest.mock import patch

from txtai.pipeline import Summary


class TestSummary(unittest.TestCase):
    """
    Summary tests.
    """

    @classmethod
    def setUpClass(cls):
        """
        Create single summary instance.
        """

        cls.text = (
            "Search is the base of many applications. Once data starts to pile up, users want to be able to find it. It's the foundation "
            "of the internet and an ever-growing challenge that is never solved or done. The field of Natural Language Processing (NLP) is "
            "rapidly evolving with a number of new developments. Large-scale general language models are an exciting new capability "
            "allowing us to add amazing functionality quickly with limited compute and people. Innovation continues with new models "
            "and advancements coming in at what seems a weekly basis. This article introduces txtai, an AI-powered search engine "
            "that enables Natural Language Understanding (NLU) based search in any application."
        )

        cls.summary = Summary("t5-small")

    def testSummary(self):
        """
        Test summarization of text
        """

        self.assertEqual(self.summary(self.text, minlength=15, maxlength=15), "the field of natural language processing (NLP) is rapidly evolving")

    def testSummaryBatch(self):
        """
        Test batch summarization of text
        """

        summaries = self.summary([self.text, self.text], maxlength=15)
        self.assertEqual(len(summaries), 2)

    def testSummaryBatchLengths(self):
        """
        Test batch summarization of texts with different lengths
        """

        texts = [self.text, self.text + " " + self.text, self.text]
        summaries = self.summary(texts, maxlength=15)
        self.assertEqual(len(summaries), 3)
        self.assertTrue(all(summary and summary not in texts for summary in summaries))

        # Inputs that span multiple batches keep their order
        batchsize = self.summary.batchsize
        try:
            self.summary.batchsize = 2
            self.assertEqual(self.summary(texts, maxlength=15), summaries)
        finally:
            self.summary.batchsize = batchsize

    def testSummaryDecimals(self):
        """
        Test that summaries keep decimal numbers
        """

        text = (
            "The Federal Reserve raised its benchmark interest rate by 0.25 percentage points on Wednesday. "
            "Inflation, which hit 3.2 percent last month, remains above the central bank's 2 percent target. "
            "Officials said the U.S. economy continues to grow at a solid pace."
        )

        self.assertEqual(
            self.summary(text, maxlength=20),
            "the Federal Reserve raised its benchmark interest rate by 0.25 percentage points. inflation remains above the",
        )

    def testSummaryEllipsisQuotes(self):
        """
        Test that summary cleaning keeps ellipses and periods before closing quotes and brackets
        """

        self.assertEqual(self.summary.clean('He said "stop." Then he left.'), 'He said "stop." Then he left.')
        self.assertEqual(self.summary.clean("Results (see table.) are good."), "Results (see table.) are good.")
        self.assertEqual(self.summary.clean("Wait... what happened ."), "Wait... what happened.")

    def testSummaryKwargs(self):
        """
        Test that additional keyword arguments are passed to the model
        """

        with patch.object(self.summary.model, "generate", wraps=self.summary.model.generate) as generate:
            self.summary(self.text, maxlength=15, num_beams=1, no_repeat_ngram_size=2)

        self.assertEqual(generate.call_args.kwargs["num_beams"], 1)
        self.assertEqual(generate.call_args.kwargs["no_repeat_ngram_size"], 2)

    def testSummaryNoLength(self):
        """
        Test summary with no max length set
        """

        self.assertEqual(
            self.summary(self.text + self.text),
            "search is the base of many applications. Once data starts to pile up, users want to be able to find it. "
            + "Large-scale general language models are an exciting new capability allowing us to add amazing functionality quickly "
            + "with limited compute and people.",
        )

    def testSummaryPunctuation(self):
        """
        Test that punctuation stays next to periods in summary output
        """

        for text in ("A U.S.-based firm", "At 9 a.m., we left.", "He said “stop.”", "At 9 a.m.?"):
            self.assertEqual(self.summary.clean(text), text)

    def testSummaryShort(self):
        """
        Test that summarization is skipped
        """

        self.assertEqual(self.summary("Text", maxlength=15), "Text")
