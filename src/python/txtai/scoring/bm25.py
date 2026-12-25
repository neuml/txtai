"""
BM25 module
"""

from .tfidf import TFIDF

# Core library imports
from ..util import Library

np = Library().numpy()


class BM25(TFIDF):
    """
    Best matching (BM25) scoring.
    """

    def __init__(self, config=None):
        super().__init__(config)

        # BM25 configurable parameters
        self.k1 = self.config.get("k1", 1.2)
        self.b = self.config.get("b", 0.75)

        # Validate parameters: k1 controls term frequency saturation and
        # must be non-negative, b controls length normalization and must
        # be between 0 and 1. Invalid values silently produce empty or
        # inverted rankings.
        if not isinstance(self.k1, (int, float)) or not 0 <= self.k1 < float("inf"):
            raise ValueError(f"BM25 k1 parameter must be a finite non-negative number, got {self.k1}")

        if not isinstance(self.b, (int, float)) or not 0 <= self.b <= 1:
            raise ValueError(f"BM25 b parameter must be between 0 and 1, got {self.b}")

    def computeidf(self, freq):
        # Calculate BM25 IDF score
        return np.log(1 + (self.total - freq + 0.5) / (freq + 0.5))

    def score(self, freq, idf, length):
        # No documents indexed (or all deleted), avgdl is 0 and there
        # is nothing to score against
        if not self.avgdl:
            return idf * 0

        # Calculate BM25 score
        k = self.k1 * ((1 - self.b) + self.b * length / self.avgdl)
        return idf * (freq * (self.k1 + 1)) / (freq + k)
