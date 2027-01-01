"""
Faiss ANN module tests
"""

import os
import sys
import tempfile
import unittest

from unittest.mock import patch

import numpy as np

from txtai.ann import ANNFactory

from .base import DenseTest


class TestFaiss(DenseTest):
    """
    Faiss ANN tests.
    """

    def testFaiss(self):
        """
        Test Faiss backend
        """

        self.runTests("faiss")

    def testFaissBinary(self):
        """
        Test Faiss backend with a binary hash index
        """

        ann = ANNFactory.create({"backend": "faiss", "quantize": 1, "dimensions": 240 * 8, "faiss": {"components": "BHash32"}})

        # Generate and index dummy data
        data = np.random.rand(100, 240).astype(np.uint8)
        ann.index(data)

        # Generate query vector and test search
        query = np.random.rand(240).astype(np.uint8)
        self.assertGreater(ann.search(np.array([query]), 1)[0][0][1], 0)

    def testFaissCustom(self):
        """
        Test Faiss backend with custom settings
        """

        # Test with custom settings
        self.runTests("faiss", {"faiss": {"nprobe": 2, "components": "PCA16,IDMap,SQ8", "sample": 1.0}}, False)
        self.runTests("faiss", {"faiss": {"components": "IVF,SQ8"}}, False)

    @patch("platform.system")
    def testFaissMacOS(self, system):
        """
        Test Faiss backend with macOS
        """

        # Run test
        system.return_value = "Darwin"

        # pylint: disable=C0415, W0611
        # Force reload of class
        name = "txtai.ann.dense.faiss"
        module = sys.modules[name]
        del sys.modules[name]
        import txtai.ann.dense.faiss

        # Run tests
        self.runTests("faiss")

        # Restore original module
        sys.modules[name] = module

    @unittest.skipIf(os.name == "nt", "mmap not supported on Windows")
    def testFaissMmap(self):
        """
        Test Faiss backend with mmap enabled
        """

        # Test to with mmap enabled
        self.runTests("faiss", {"faiss": {"mmap": True}}, False)

    @unittest.skipIf(os.name == "nt", "mmap not supported on Windows")
    def testFaissMmapUpdate(self):
        """
        Test Faiss append and delete checks with a memory-mapped IVF index
        """

        ann, _ = self.faissmodel(100, {"components": "IVF2,Flat"})
        path = os.path.join(tempfile.gettempdir(), "ann.faiss.mmap")
        ann.save(path)

        for method in ["append", "delete"]:
            with self.subTest(method=method):
                # In-memory index supports updates
                ann.implements(method)

                # Memory-mapped IVF index has read-only inverted lists
                mmap = ANNFactory.create({**ann.config, "faiss": {**ann.config["faiss"], "mmap": True}})
                mmap.load(path)
                with self.assertRaises(NotImplementedError):
                    mmap.implements(method)

    def testFaissNprobeClamp(self):
        """
        Test Faiss default nprobe clamp
        """

        ann, _ = self.faissmodel(5001, {"sample": 0.01})
        self.assertGreater(round(ann.cells(ann.count()) / 16), ann.backend.nlist)
        self.assertEqual(ann.nprobe(), ann.backend.nlist)

    def testFaissNprobeConfigured(self):
        """
        Test configured Faiss nprobe values
        """

        for nprobe in [1, 3]:
            with self.subTest(nprobe=nprobe):
                ann, _ = self.faissmodel(100, {"components": "IVF2,Flat", "nprobe": nprobe})
                self.assertEqual(ann.nprobe(), nprobe)

    def testFaissNprobeResults(self):
        """
        Test Faiss default nprobe clamp results
        """

        ann, rng = self.faissmodel(5001, {"sample": 0.01})
        queries = rng.random((10, 8), dtype=np.float32)
        self.normalize(queries)

        default = ann.search(queries, 5)
        ann.config["faiss"]["nprobe"] = ann.backend.nlist
        full = ann.search(queries, 5)

        self.assertEqual(default, full)

    def testFaissNprobeSmall(self):
        """
        Test Faiss default nprobe clamp on a small index
        """

        ann, _ = self.faissmodel(100, {"components": "IVF2,Flat"})
        self.assertEqual(ann.backend.nlist, 2)
        self.assertEqual(ann.nprobe(), ann.backend.nlist)

    def testFaissNprobeUnchanged(self):
        """
        Test Faiss default nprobe without a clamp
        """

        ann, _ = self.faissmodel(5001, {"components": "IVF16,Flat"})
        expected = round(ann.cells(ann.count()) / 16)
        self.assertLessEqual(expected, ann.backend.nlist)
        self.assertEqual(ann.nprobe(), expected)

    def testFaissNprobeWrapped(self):
        """
        Test the probe count used by an IVF index behind a PCA transform
        """

        # pylint: disable=C0415
        from faiss import extract_index_ivf

        ann, rng = self.faissmodel(512, {"components": "PCA8,IVF4,Flat", "nprobe": 2})
        queries = rng.random((16, 8), dtype=np.float32)
        self.normalize(queries)
        index = extract_index_ivf(ann.backend)

        ann.search(queries, 1)
        self.assertEqual(index.nprobe, 2)

        # Without an override the default probes all four lists
        del ann.config["faiss"]["nprobe"]
        index.nprobe = 4
        _, ids = ann.backend.search(queries, 1)
        index.nprobe = 1
        results = ann.search(queries, 1)
        self.assertEqual(index.nprobe, 4)
        self.assertEqual([row[0][0] for row in results], ids[:, 0].tolist())

    def testFaissQuantizeDisabled(self):
        """
        Test that quantize: false disables Faiss storage quantization
        """

        for quantize, expected in [(False, "IDMap,Flat"), (True, "IDMap,SQ8")]:
            with self.subTest(quantize=quantize):
                ann = ANNFactory.create({"backend": "faiss", "dimensions": 4, "quantize": quantize})
                self.assertEqual(ann.configure(100, 100), expected)

    def testFaissSearchLimit(self):
        """
        Test Faiss search limit is bound to the index count
        """

        ann, rng = self.faissmodel(5, {})
        queries = rng.random((2, 8), dtype=np.float32)
        self.normalize(queries)

        # Faiss pads search results when the limit exceeds the index count
        results = ann.search(queries, 10)
        self.assertEqual([len(result) for result in results], [5, 5])
        self.assertTrue(all(uid >= 0 for result in results for uid, _ in result))

        # Limits within the index count are unchanged
        self.assertEqual([len(result) for result in ann.search(queries, 5)], [5, 5])
        self.assertEqual([len(result) for result in ann.search(queries, 2)], [2, 2])

        # Non-positive limits return empty results
        self.assertEqual(ann.search(queries, 0), [[], []])
        self.assertEqual(ann.search(queries, -1), [[], []])

        # An empty index returns empty results
        empty, _ = self.faissmodel(0, {})
        self.assertEqual(empty.search(queries, 5), [[], []])

    def faissmodel(self, length, settings):
        """
        Builds a seeded Faiss model.

        Args:
            length: number of rows to generate
            settings: Faiss settings

        Returns:
            Faiss model and random number generator
        """

        rng = np.random.default_rng(0)
        data = rng.random((length, 8), dtype=np.float32)
        self.normalize(data)

        model = ANNFactory.create({"backend": "faiss", "dimensions": data.shape[1], "faiss": settings})
        model.index(data)

        return model, rng
