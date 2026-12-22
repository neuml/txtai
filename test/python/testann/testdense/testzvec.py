"""
Zvec ANN module tests
"""

import numpy as np

from txtai.ann import ANNFactory

from .base import DenseTest


class TestZvec(DenseTest):
    """
    Zvec ANN tests.
    """

    def testZvec(self):
        """
        Test zvec backend
        """

        self.runTests("zvec")
        self.deletenumpy("zvec")

    def testZvecCustom(self):
        """
        Test zvec backend with custom settings
        """

        self.runTests("zvec", {"zvec": {"efconstruction": 100, "m": 16, "efsearch": 50}})

        # Test invalid file path handled
        with self.assertRaises(FileNotFoundError):
            ann = ANNFactory.create({"backend": "zvec"})
            ann.load("non-exist-path")

    def testZvecDatatype(self):
        """
        Test zvec backend vector data type setting
        """

        # fp32 is the default, fp16 is a supported alternative
        for datatype, expected in (("fp32", "VECTOR_FP32"), ("fp16", "VECTOR_FP16")):
            self.runTests("zvec", {"zvec": {"datatype": datatype}}, update=False)

            ann = ANNFactory.create({"backend": "zvec", "dimensions": 8, "zvec": {"datatype": datatype}})
            self.assertEqual(ann.datatype().name, expected)

        # int8 stores integer vectors
        data = np.random.randint(0, 100, (100, 8)).astype(np.int8)
        ann = ANNFactory.create({"backend": "zvec", "dimensions": data.shape[1], "zvec": {"datatype": "int8"}})
        ann.index(data)

        self.assertEqual(ann.count(), 100)
        self.assertEqual(len(ann.search(data[:1], 1)[0]), 1)

        # Unsupported values are rejected with the supported options
        ann = ANNFactory.create({"backend": "zvec", "dimensions": 8, "zvec": {"datatype": "fp64"}})
        with self.assertRaises(ValueError):
            ann.index(np.random.rand(4, 8).astype(np.float32))

    def testZvecIndex(self):
        """
        Test zvec backend index types
        """

        data = np.random.rand(1000, 240).astype(np.float32)
        self.normalize(data)

        # Index settings and expected build settings
        for settings, expected in (
            ({"index": "flat"}, {}),
            ({"index": "ivf"}, {"nlist": 25}),
            ({"index": "ivf", "nlist": 16, "nprobe": 4}, {"nlist": 16}),
            ({"index": "ivfrabitq"}, {"nlist": 25, "nbits": 7}),
            ({"index": "ivfrabitq", "nlist": 16, "nprobe": 4, "nbits": 4, "refine": False}, {"nlist": 16, "nbits": 4}),
            ({"index": "hnswrabitq"}, {"efconstruction": 200, "m": 50, "nbits": 7}),
            (
                {"index": "hnswrabitq", "nbits": 4, "m": 16, "efconstruction": 100, "efsearch": 50, "refine": False},
                {"efconstruction": 100, "m": 16, "nbits": 4},
            ),
            ({"index": "diskann", "maxdegree": 32, "listsize": 64, "searchlistsize": 100}, {"maxdegree": 32, "listsize": 64}),
        ):
            ann = ANNFactory.create({"backend": "zvec", "dimensions": data.shape[1], "zvec": settings})
            ann.index(data)

            expected = {**expected, "index": settings["index"]}
            self.assertEqual({key: ann.config["build"]["settings"][key] for key in expected}, expected)

            results = ann.search(data[:1], 10)[0]
            self.assertEqual(len(results), 10)

            # Results without refinement have estimated scores, otherwise the query vector matches itself
            if settings.get("refine", True):
                self.assertEqual(results[0][0], 0)
                self.assertAlmostEqual(results[0][1], 1.0, places=4)

            ann.close()

    def testZvecIndexInvalid(self):
        """
        Test zvec backend with an unsupported index
        """

        ann = ANNFactory.create({"backend": "zvec", "dimensions": 8, "zvec": {"index": "unknown"}})
        with self.assertRaises(ValueError):
            ann.index(np.random.rand(4, 8).astype(np.float32))

    def testZvecNonPositiveLimit(self):
        """
        Test Zvec with zero and negative limits
        """

        # Generate query vectors
        queries = np.random.rand(2, 240).astype(np.float32)
        self.normalize(queries)

        model = self.backend("zvec", length=100)

        for limit in (0, -1):
            with self.subTest(limit=limit):
                self.assertEqual(model.search(queries[:1], limit), [[]])
                self.assertEqual(model.search(queries, limit), [[], []])
