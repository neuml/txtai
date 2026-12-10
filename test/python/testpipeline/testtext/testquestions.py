"""
Questions module tests
"""

import unittest

from txtai.pipeline import Questions


class TestQuestions(unittest.TestCase):
    """
    Questions tests.
    """

    def testContext(self):
        """
        Test that answers are taken from the context and not from the question
        """

        questions = Questions("distilbert-base-cased-distilled-squad", gpu=False)

        # The contexts don't have an answer and the best spans for these questions are in the questions
        self.assertEqual(questions(["Who founded the company Acme Rockets in 1999?"], ["The weather today is sunny and warm."]), [None])
        self.assertEqual(questions(["Who did the famous inventor Bob Smith marry?"], ["Nothing to see here."]), [None])

    def testNoAnswer(self):
        """
        Test unmapped span tokens alongside an ordinary context span
        """

        questions = Questions("distilbert-base-cased-distilled-squad", gpu=False)
        context = "Paris is the capital of France."
        tokens = questions.tokenizer("What is the capital of France?", context, return_tensors="pt")
        cls = tokens["input_ids"][0].tolist().index(questions.tokenizer.cls_token_id)
        start = tokens.char_to_token(0, sequence_index=1)
        end = tokens.char_to_token(4, sequence_index=1)

        self.assertIsNone(questions.answer(context, tokens, cls, cls))
        self.assertEqual(questions.answer(context, tokens, start, end), "Paris")

    def testSpanOrder(self):
        """
        Test that the answer span doesn't end before it starts
        """

        questions = Questions("distilbert-base-cased-distilled-squad", gpu=False)
        context = "US tops 5 million confirmed virus cases. Make huge profits without work, earn up to $100,000 a day."
        self.assertEqual(questions(["What is the profit?"], [context]), ["$100,000 a day"])
