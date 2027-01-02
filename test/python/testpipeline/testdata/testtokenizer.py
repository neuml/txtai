"""
Tokenizer module tests
"""

import unittest

from txtai.pipeline import Tokenizer


class TestTokenizer(unittest.TestCase):
    """
    Tokenizer tests.
    """

    def testAlphanumTokenize(self):
        """
        Test alphanumeric tokenization
        """

        # Alphanumeric tokenization through backwards compatible static method
        self.assertEqual(Tokenizer.tokenize("Y this is a test!"), ["test"])
        self.assertEqual(Tokenizer.tokenize("abc123 ABC 123"), ["abc123", "abc"])

        # Alphanumeric tokenization keeps uppercase tokens when lowercasing is disabled
        self.assertEqual(Tokenizer.tokenize("Abc123 ABC 123 Y", lowercase=False), ["Abc123", "ABC"])

    def testEmptyTokenize(self):
        """
        Test handling empty and None inputs
        """

        # Test that parser can handle empty or None strings
        self.assertEqual(Tokenizer.tokenize(""), [])
        self.assertEqual(Tokenizer.tokenize(None), None)

    def testListTokenize(self):
        """
        Test tokenizing a list of texts
        """

        tokenizer = Tokenizer()
        self.assertEqual(tokenizer(["Hello, World!", "text to tokenize"]), [["hello", "world"], ["text", "to", "tokenize"]])
        self.assertEqual(tokenizer([]), [])

    def testNgramCombiningMarks(self):
        """
        Test that vowel signs and accents stay within ngram words
        """

        tokenizer = Tokenizer(ngrams=3)
        self.assertEqual(tokenizer("किताब"), ["कित", "िता", "ताब"])
        self.assertEqual(tokenizer("\u0301-cafe\u0301,tea"), ["caf", "afe", "fe\u0301", "tea"])

    def testNgramFormatJoiners(self):
        """
        Test that ZWNJ and ZWJ stay within ngram words while stripping outer and isolated joiners
        """

        tokenizer = Tokenizer(ngrams=3)

        # Persian ZWNJ words retain internal joiners and produce non-empty trigrams
        words = ["می\u200cروم", "کتاب\u200cها", "برنامه\u200cنویسی", "آن\u200cها", "می\u200cشد", "می\u200cزد", "بی\u200cجا"]
        self.assertEqual(list(tokenizer.ngramwords(" ".join(words))), words)
        for word in words:
            trigrams = tokenizer(word)
            self.assertTrue(trigrams)
            self.assertEqual(trigrams, [word[x : x + 3] for x in range(len(word) - 2)])

        # Consecutive internal joiners stay joined; leading, trailing, isolated, and punctuation-adjacent joiners strip cleanly
        self.assertEqual(list(tokenizer.ngramwords("می\u200c\u200cشود")), ["می\u200c\u200cشود"])
        self.assertEqual(tokenizer("می\u200c\u200cشود"), ["می\u200c", "ی\u200c\u200c", "\u200c\u200cش", "\u200cشو", "شود"])
        self.assertEqual(list(tokenizer.ngramwords("\u200cسلام\u200c")), ["سلام"])
        self.assertEqual(list(tokenizer.ngramwords("سلام\u200c دنیا")), ["سلام", "دنیا"])
        self.assertEqual(list(tokenizer.ngramwords("سلام\u200c-دنیا")), ["سلام", "دنیا"])
        self.assertEqual(list(tokenizer.ngramwords("\u200c\u200d")), [])
        self.assertEqual(tokenizer("\u200c\u200d"), [])

        # Indic ZWJ and ZWNJ conjuncts stay intact
        self.assertEqual(list(tokenizer.ngramwords("क्\u200dष क्\u200cष")), ["क्\u200dष", "क्\u200cष"])
        self.assertEqual(tokenizer("क्\u200dष"), ["क्\u200d", "्\u200dष"])
        self.assertEqual(tokenizer("क्\u200cष"), ["क्\u200c", "्\u200cष"])

    def testNgramStopwords(self):
        """
        Test stop words are removed before words are split into ngrams
        """

        # Default stop words
        tokenizer = Tokenizer(ngrams=2, stopwords=True)
        self.assertEqual(tokenizer("The cat"), ["ca", "at"])

        # Custom stop words
        tokenizer = Tokenizer(ngrams=3, stopwords=["there"])
        self.assertEqual(tokenizer("There is the theme"), ["the", "the", "hem", "eme"])

        # Custom ZWNJ stop words
        tokenizer = Tokenizer(ngrams=3, stopwords=["می\u200cروم", "می\u200cشود"])
        self.assertEqual(tokenizer("می\u200cروم کتاب\u200cها می\u200cشود"), ["کتا", "تاب", "اب\u200c", "ب\u200cه", "\u200cها"])

    def testNgramTokenize(self):
        """
        Test ngram tokenization
        """

        # Standard ngram tokenization
        tokenizer = Tokenizer(lowercase=True, ngrams=3)
        result = tokenizer("NGRAM TEST")
        self.assertIn("ngr", result)

        # Case sensitive ngram tokenization
        tokenizer = Tokenizer(lowercase=False, ngrams=3)
        result = tokenizer("NGRAM TEST")
        self.assertIn("NGR", result)

        # Unique ngrams keep the order they first appear in
        tokenizer = Tokenizer(ngrams={"ngrams": 2, "unique": True})
        self.assertEqual(tokenizer("hello hello"), ["he", "el", "ll", "lo"])

    def testStandardTokenize(self):
        """
        Test standard tokenization
        """

        # Default standard tokenizer parameters
        tokenizer = Tokenizer()

        # Define token tests
        tests = [
            ("Y this is a test!", ["y", "this", "is", "a", "test"]),
            ("abc123 ABC 123", ["abc123", "abc", "123"]),
            ("Testing hy-phenated words", ["testing", "hy", "phenated", "words"]),
            ("111-111-1111", ["111", "111", "1111"]),
            ("Test.1234", ["test", "1234"]),
        ]

        # Run through tests
        for test, result in tests:
            # Unicode Text Segmentation per Unicode Annex #29
            self.assertEqual(tokenizer(test), result)

    def testStopwordCase(self):
        """
        Test custom stop words follow the tokenizer's lowercasing setting
        """

        self.assertEqual(Tokenizer(stopwords=["This"])("This is a test"), ["is", "a", "test"])
        self.assertEqual(Tokenizer(lowercase=False, stopwords=["This"])("This is a test"), ["is", "a", "test"])

    def testStopwordCollections(self):
        """
        Test custom stop words supplied as collections
        """

        for stopwords in (("this", "that"), {"this", "that"}, frozenset({"this", "that"})):
            tokenizer = Tokenizer(stopwords=stopwords)
            self.assertIsInstance(tokenizer.stopwords, list)
            self.assertEqual(tokenizer("This test and that word"), ["test", "and", "word"])
