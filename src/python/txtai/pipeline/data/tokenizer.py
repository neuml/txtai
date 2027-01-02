"""
Tokenizer module
"""

import re
import string
import unicodedata

from ..base import Pipeline

# Core library imports
from ...util import Library

regex = Library().regex()


class Tokenizer(Pipeline):
    """
    Tokenizes text into tokens using one of the following methods.

      1. Split using word boundary rules from the Unicode Text Segmentation algorithm (see Unicode Standard Annex #29).
         This is similar to the standard tokenizer in Apache Lucene and works well for most languages.

      2. Tokenization method that only accepts alphanumeric tokens from the Latin alphabet. This is a backwards compatible mode
         that was the default with older versions of txtai.

      3. Tokenize on whitespace

      4. Tokenize using a provided regular expression
    """

    # fmt: off
    # English Stop Word List (Standard stop words used by Apache Lucene)
    STOP_WORDS = {"a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it",
                  "no", "not", "of", "on", "or", "such", "that", "the", "their", "then", "there", "these",
                  "they", "this", "to", "was", "will", "with"}
    # fmt: on

    @staticmethod
    def tokenize(text, lowercase=True, emoji=True, alphanum=True, stopwords=True, whitespace=False, regexp=None, ngrams=None):
        """
        Tokenizes text into a list of tokens. The default backwards compatible parameters filter out English stop words and only
        accept alphanumeric tokens.

        Args:
            text: input text
            lowercase: lower cases all tokens if True, defaults to True
            emoji: tokenize emoji in text if True, defaults to True
            alphanum: requires 2+ character alphanumeric tokens if True, defaults to True
            stopwords: removes provided stop words if a list, tuple, set or frozenset; removes default English stop words if True, defaults to True
            whitespace: tokenize on whitespace if True, defaults to False
            regexp: tokenize using the provided regular expression, defaults to None
            ngrams: tokenize into ngrams, defaults to None, supports int or dict

        Returns:
            list of tokens
        """

        # Create a tokenizer with backwards compatible settings
        return Tokenizer(lowercase, emoji, alphanum, stopwords, whitespace, regexp, ngrams)(text)

    def __init__(self, lowercase=True, emoji=True, alphanum=False, stopwords=False, whitespace=False, regexp=None, ngrams=None):
        """
        Creates a new tokenizer. The default parameters segment text per Unicode Standard Annex #29.

        Args:
            lowercase: lower cases all tokens if True, defaults to True
            emoji: tokenize emoji in text if True, defaults to True
            alphanum: requires 2+ character alphanumeric tokens if True, defaults to False
            stopwords: removes provided stop words if a list, tuple, set or frozenset; removes default English stop words if True, defaults to False
            whitespace: tokenize on whitespace if True, defaults to False
            regexp: tokenize using the provided regular expression, defaults to None
            ngrams: tokenize into ngrams, defaults to None, supports int or dict
        """

        # Lowercase
        self.lowercase = lowercase

        # Text segmentation
        self.alphanum, self.whitespace, self.regexp, self.ngrams, self.segment = None, whitespace, None, None, None
        if alphanum:
            # Alphanumeric regex that accepts tokens that meet following rules:
            #  - Strings to be at least 2 characters long AND
            #  - At least 1 non-trailing alpha character in string
            # Note: The standard Python re module is much faster than regex for this expression
            self.alphanum = re.compile(r"^\d*[a-zA-Z][\-.0-9:_a-zA-Z]{1,}$")
        elif regexp:
            # Regular expression for tokenization
            self.regexp = regex.compile(regexp)
        elif ngrams:
            # Ngram tokenization configuration
            self.ngrams = ngrams if isinstance(ngrams, dict) else {"ngrams": ngrams}
        else:
            # Text segmentation per Unicode Standard Annex #29
            pattern = r"\w\p{Extended_Pictographic}\p{WB:RegionalIndicator}" if emoji else r"\w"
            self.segment = regex.compile(rf"[{pattern}](?:\B\S)*", flags=regex.WORD)

        # Stop words
        if isinstance(stopwords, (list, tuple, set, frozenset)):
            self.stopwords = [word.lower() if lowercase and isinstance(word, str) else word for word in stopwords]
        else:
            self.stopwords = Tokenizer.STOP_WORDS if stopwords else False

    def __call__(self, text):
        """
        Tokenizes text into a list of tokens.

        Args:
            text: input text|list

        Returns:
            list of tokens
        """

        # Tokenize each element when input is a list
        if isinstance(text, list):
            return [self(x) for x in text]

        # Check for None and skip processing
        if text is None:
            return None

        # Lowercase
        text = text.lower() if self.lowercase else text

        if self.alphanum:
            # Text segmentation using standard split
            tokens = [token.strip(string.punctuation) for token in text.split()]

            # Filter on alphanumeric strings.
            tokens = [token for token in tokens if re.match(self.alphanum, token)]
        elif self.whitespace:
            # Text segmentation using whitespace
            tokens = text.split()
        elif self.regexp:
            # Text segmentation using a custom regular expression
            tokens = regex.findall(self.regexp, text)
        elif self.ngrams:
            # Ngram tokenizer
            tokens = self.ngramtokenize(text)
        else:
            # Text segmentation per Unicode Standard Annex #29
            tokens = regex.findall(self.segment, text)

        # Stop words, the ngram tokenizer removes them from words before they are split into ngrams
        if self.stopwords and (self.whitespace or not self.ngrams):
            tokens = [token for token in tokens if token not in self.stopwords]

        return tokens

    def ngramtokenize(self, text):
        """
        Tokenizes input text into ngrams.

        Args:
            text: input text

        Return:
            [ngrams]
        """

        # Ngram configuration
        number = self.ngrams.get("ngrams", 3)
        nmin = self.ngrams.get("nmin", number)
        nmax = self.ngrams.get("nmax", number)

        lpad = self.ngrams.get("lpad", "")
        rpad = self.ngrams.get("rpad", "")
        unique = self.ngrams.get("unique", False)
        edge = self.ngrams.get("edge", False)

        # Words with stop words removed
        words = (word for word in self.ngramwords(text) if not self.stopwords or word not in self.stopwords)

        # Generate ngrams
        ngrams = []
        for word in words:
            word = f"{lpad}{word}{rpad}"
            for n in range(nmin, min(nmax, len(word)) + 1):
                for x in range(0, len(word) - n + 1):
                    if not edge or x == 0:
                        ngrams.append(word[x : x + n])

        # Reduce to unique ngrams in the order they first appear, if necessary and return
        return list(dict.fromkeys(ngrams)) if unique else ngrams

    def ngramwords(self, text):
        """
        Yields words for ngram tokenization, retaining marks and word-internal joiners attached to a word.
        """

        if text.isascii():
            yield from (word for word in re.split(r"\W+", text) if word)
            return

        start, end = None, 0
        for index, char in enumerate(text):
            if char.isalnum() or char == "_":
                if start is None:
                    start = index
                end = index + 1
            elif start is not None:
                if unicodedata.category(char).startswith("M"):
                    end = index + 1
                elif char not in ("\u200c", "\u200d"):
                    yield text[start:end]
                    start = None

        if start is not None:
            yield text[start:end]
