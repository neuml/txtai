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

    def testZvecDiskANN(self):
        """
        Test zvec backend with a DiskANN index
        """

        self.runTests("zvec", {"zvec": {"index": "diskann"}})
        self.deletenumpy("zvec", {"zvec": {"index": "diskann"}})

        # Custom settings
        ann = self.backend("zvec", {"zvec": {"index": "diskann", "maxdegree": 32, "listsize": 64, "searchlistsize": 100}}, 1000)
        self.assertEqual(ann.config["build"]["settings"]["maxdegree"], 32)
        self.assertEqual(ann.config["build"]["settings"]["listsize"], 64)
        self.assertEqual(len(ann.search(np.random.rand(1, 240).astype(np.float32), 10)[0]), 10)

    def testZvecFlat(self):
        """
        Test zvec backend with a flat index
        """

        self.runTests("zvec", {"zvec": {"index": "flat"}})
        self.deletenumpy("zvec", {"zvec": {"index": "flat"}})

    def testZvecHNSWRabitQ(self):
        """
        Test zvec backend with a HNSW-RaBitQ index
        """

        self.runTests("zvec", {"zvec": {"index": "hnswrabitq"}})
        self.deletenumpy("zvec", {"zvec": {"index": "hnswrabitq"}})

        # Custom settings
        ann = self.backend(
            "zvec", {"zvec": {"index": "hnswrabitq", "nbits": 4, "m": 16, "efconstruction": 100, "efsearch": 50, "refine": False}}, 1000
        )
        self.assertEqual(ann.config["build"]["settings"]["nbits"], 4)
        self.assertEqual(len(ann.search(np.random.rand(1, 240).astype(np.float32), 10)[0]), 10)

    def testZvecIndexInvalid(self):
        """
        Test zvec backend with an unsupported index
        """

        ann = ANNFactory.create({"backend": "zvec", "dimensions": 8, "zvec": {"index": "unknown"}})
        with self.assertRaises(ValueError):
            ann.index(np.random.rand(4, 8).astype(np.float32))

    def testZvecIVF(self):
        """
        Test zvec backend with an IVF index
        """

        self.runTests("zvec", {"zvec": {"index": "ivf"}})
        self.deletenumpy("zvec", {"zvec": {"index": "ivf"}})

        # Number of IVF cells defaults to min(4 * sqrt(count), count / 39)
        ann = self.backend("zvec", {"zvec": {"index": "ivf"}})
        self.assertEqual(ann.config["build"]["settings"]["nlist"], 256)

    def testZvecIVFCustom(self):
        """
        Test zvec backend with an IVF index and custom settings
        """

        self.runTests("zvec", {"zvec": {"index": "ivf", "nlist": 16, "nprobe": 4}})

        ann = self.backend("zvec", {"zvec": {"index": "ivf", "nlist": 16}})
        self.assertEqual(ann.config["build"]["settings"]["nlist"], 16)

    def testZvecIVFRabitQ(self):
        """
        Test zvec backend with an IVF-RaBitQ index
        """

        self.runTests("zvec", {"zvec": {"index": "ivfrabitq"}})
        self.deletenumpy("zvec", {"zvec": {"index": "ivfrabitq"}})

        # Custom settings
        ann = self.backend("zvec", {"zvec": {"index": "ivfrabitq", "nlist": 16, "nprobe": 4, "nbits": 4, "refine": False}}, 1000)
        self.assertEqual(ann.config["build"]["settings"]["nlist"], 16)
        self.assertEqual(ann.config["build"]["settings"]["nbits"], 4)
        self.assertEqual(len(ann.search(np.random.rand(1, 240).astype(np.float32), 10)[0]), 10)
