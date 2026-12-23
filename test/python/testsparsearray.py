"""
SparseArray module tests
"""

import unittest

from io import BytesIO

from scipy.sparse import csc_matrix, csr_matrix

from txtai.util import SparseArray


class TestSparseArray(unittest.TestCase):
    """
    SparseArray tests.
    """

    def testRoundTrip(self):
        """
        Test that sparse matrix coordinates survive serialization.
        """

        serializer = SparseArray()
        for matrix in (csr_matrix, csc_matrix):
            for values in ([[0, 2], [3, 0]], [[0, 2, 0], [3, 0, 4]]):
                with self.subTest(matrix=matrix, values=values):
                    stream = BytesIO()
                    serializer.save(stream, matrix(values))
                    stream.seek(0)
                    self.assertEqual(serializer.load(stream).toarray().tolist(), values)
