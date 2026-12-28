"""
Data prepare module tests
"""

import unittest

from txtai.data import Labels


class TestPrepare(unittest.TestCase):
    """
    Data prepare tests.
    """

    def testMissingKeys(self):
        """
        Test rows missing a key stay aligned with their own values
        """

        def tokenizer(*texts, **kwargs):
            return {"input_ids": [[len(text)] if text else [] for text in texts[0]]}

        labels = Labels(tokenizer, ("text", None, "label"), 128)
        rows = [{"text": "aaa", "label": 1}, {"label": 2}, {"text": "c", "label": 3}]

        train, _ = labels(rows, None, None, 32)

        # The row without text keeps its own label and the last row keeps its text.
        self.assertEqual(list(train), [{"input_ids": [3], "label": 1}, {"input_ids": [], "label": 2}, {"input_ids": [1], "label": 3}])

    def testLateKeys(self):
        """
        Test a key that first appears in a later row is padded for earlier rows
        """

        def tokenizer(*texts, **kwargs):
            return {"input_ids": [[len(text)] if text else [] for text in texts[0]]}

        labels = Labels(tokenizer, ("text", None, "label"), 128)
        rows = [{"text": "aaa"}, {"text": "c", "label": 3}]

        train, _ = labels(rows, None, None, 32)

        self.assertEqual(list(train), [{"input_ids": [3], "label": None}, {"input_ids": [1], "label": 3}])
