"""
Hybrid score calibration tests
"""

import math
import unittest

from txtai.embeddings.search.hybrid import Hybrid, LogOdds
from txtai.scoring import ScoringFactory


class TestHybrid(unittest.TestCase):
    """
    Deterministic hybrid fusion tests without model inference.
    """

    def testCalibrationControls(self):
        """
        Test that odd, tied, singleton and absent positive scores preserve calibration
        """

        for scores, expected in [([0.9, 0.1, 0.5], 0.5), ([0.4, 0.4], 0.4), ([0.3], 0.3), ([], 0.0), ([0.0, -1.0], 0.0)]:
            with self.subTest(scores=scores):
                median, alpha = LogOdds().calibrate(scores)
                self.assertAlmostEqual(median, expected)
                self.assertGreater(alpha, 0.0)

    def testEvenMedian(self):
        """
        Test that even candidate sets use the midpoint of the two central scores
        """

        for scores, expected in [([0.8, 0.2], 0.5), ([0.9, 0.1, 0.3, 0.5], 0.4), ([0.0, -1.0, 0.8, 0.2], 0.5)]:
            with self.subTest(scores=scores):
                median, _ = LogOdds().calibrate(scores)
                self.assertAlmostEqual(median, expected)

    def testEvenMedianFusion(self):
        """
        Test that median calibration preserves dense evidence against sparse-only matches
        """

        scoring = ScoringFactory.create({"method": "bm25", "normalize": "bb25"})
        fusion = Hybrid(scoring)
        results = fusion(([("a", 0.8), ("b", 0.2)], [("c", 0.55), ("a", 0.5)]), [0.5, 0.5], 3)

        self.assertEqual([uid for uid, _ in results], ["a", "c", "b"])
        scores = dict(results)
        # Dense a has standardized logit +1; its neutral sparse probability contributes zero.
        self.assertAlmostEqual(scores["a"], 1 / (1 + math.exp(-math.sqrt(2) / 2)))
        self.assertAlmostEqual(scores["b"], 1 / (1 + math.exp(0.5)))
        self.assertAlmostEqual(scores["c"], 1 / (1 + math.exp(-0.5 * math.log(0.55 / 0.45))))

    def testReciprocalRankFusion(self):
        """
        Test that unnormalized scores are fused with weight / (k + rank), k = 0 by default
        """

        dense = [("a", 0.9), ("b", 0.8), ("c", 0.7), ("d", 0.6)]
        sparse = [("e", 12.0), ("b", 11.0), ("c", 10.0), ("f", 9.0)]

        # Default k = 0: weight / rank
        fusion = Hybrid(ScoringFactory.create({"method": "bm25", "terms": True}))
        self.assertEqual(fusion.method, fusion.rrf)
        scores = dict(fusion((dense, sparse), [0.5, 0.5], 6))
        self.assertAlmostEqual(scores["a"], 0.5)
        self.assertAlmostEqual(scores["b"], 0.5 / 2 + 0.5 / 2)
        self.assertAlmostEqual(scores["c"], 0.5 / 3 + 0.5 / 3)
        self.assertAlmostEqual(scores["e"], 0.5)

        # k = 60 ranks results found by both indexes first, as in Cormack et al. (2009)
        fusion = Hybrid(ScoringFactory.create({"method": "bm25", "terms": True, "rrf": 60}))
        results = fusion((dense, sparse), [0.5, 0.5], 4)
        self.assertEqual([uid for uid, _ in results], ["b", "c", "a", "e"])
        scores = dict(results)
        self.assertAlmostEqual(scores["b"], 0.5 / 62 + 0.5 / 62)
        self.assertAlmostEqual(scores["c"], 0.5 / 63 + 0.5 / 63)
        self.assertAlmostEqual(scores["a"], 0.5 / 61)
        self.assertAlmostEqual(scores["e"], 0.5 / 61)

        # Zero weight ignores that index
        self.assertEqual(fusion((dense, sparse), [0.0, 1.0], 2), [("e", 1 / 61), ("b", 1 / 62)])

        # Invalid values
        for value in [-1, "60", True]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    Hybrid(ScoringFactory.create({"method": "bm25", "terms": True, "rrf": value}))
