"""
Embeddings module tests
"""

import json
import os
import tempfile
import unittest

from unittest.mock import patch

import numpy as np

from txtai.embeddings import Documents, Embeddings, IndexIds, Reducer
from txtai.serialize import SerializeFactory


class TestEmbeddings(unittest.TestCase):
    """
    Embeddings tests.
    """

    @classmethod
    def setUpClass(cls):
        """
        Initialize test data.
        """

        cls.data = [
            "US tops 5 million confirmed virus cases",
            "Canada's last fully intact ice shelf has suddenly collapsed, forming a Manhattan-sized iceberg",
            "Beijing mobilises invasion craft along coast as Taiwan tensions escalate",
            "The National Park Service warns against sacrificing slower friends in a bear attack",
            "Maine man wins $1M from $25 lottery ticket",
            "Make huge profits without work, earn up to $100,000 a day",
        ]

        # Create embeddings model, backed by sentence-transformers & transformers
        cls.embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2"})

    @classmethod
    def tearDownClass(cls):
        """
        Cleanup data.
        """

        if cls.embeddings:
            cls.embeddings.close()

    def testArchive(self):
        """
        Test saving and loading a compressed index archive
        """

        # Index data with sparse keyword vectors and content
        embeddings = Embeddings({"keyword": True, "content": True})
        embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Generate temp file paths
        archive = os.path.join(tempfile.gettempdir(), "embeddings.archive.tar.gz")
        index = os.path.join(tempfile.gettempdir(), "embeddings.archive")

        # Save to an archive, load it and save back to the same archive
        embeddings.save(archive)
        embeddings.close()

        embeddings = Embeddings().load(archive)
        self.assertTrue(embeddings.exists(archive))
        embeddings.save(archive)

        # Save to a directory, update data and save to the archive again
        embeddings.save(index)
        embeddings.upsert([(0, "Feel good story: baby panda born", None)])
        embeddings.save(archive)
        embeddings.close()

        # Directory has the original data
        embeddings = Embeddings().load(index)
        self.assertEqual(embeddings.count(), len(self.data))
        self.assertEqual(embeddings.search("lottery ticket", 1)[0]["id"], "4")
        embeddings.close()

        # Archive has the updated data
        embeddings = Embeddings().load(archive)
        self.assertEqual(embeddings.count(), len(self.data))
        self.assertEqual(embeddings.search("feel good story", 1)[0]["id"], "0")
        embeddings.close()

    def testAutoId(self):
        """
        Test auto id generation
        """

        # Default sequence id
        embeddings = Embeddings()
        embeddings.index(self.data)

        uid = embeddings.search(self.data[4], 1)[0][0]
        self.assertEqual(uid, 4)

        # UUID
        embeddings = Embeddings(autoid="uuid4")
        embeddings.index(self.data)

        uid = embeddings.search(self.data[4], 1)[0][0]
        self.assertEqual(len(uid), 36)

    def testColumns(self):
        """
        Test custom text/object columns
        """

        embeddings = Embeddings({"keyword": True, "columns": {"text": "value"}})
        data = [{"value": x} for x in self.data]
        embeddings.index([(uid, text, None) for uid, text in enumerate(data)])

        # Run search
        uid = embeddings.search("lottery", 1)[0][0]
        self.assertEqual(uid, 4)

    def testConfigReuse(self):
        """
        Test creating multiple embeddings instances with the same config dictionary
        """

        config = {"keyword": True, "content": True}

        first, second = Embeddings(config), Embeddings(config)
        first.index(self.data)
        second.index(["Feel good story: baby panda born"])
        first.upsert(["Maine man wins $1M from $25 lottery ticket"])

        # Indexing and upserts don't modify the input config or overwrite documents in other instances
        self.assertEqual(config, {"keyword": True, "content": True})
        self.assertEqual(first.count(), len(self.data) + 1)
        self.assertEqual(first.search("select text from txtai where id = 1")[0]["text"], self.data[1])

    def testContext(self):
        """
        Test embeddings context manager
        """

        # Generate temp file path
        index = os.path.join(tempfile.gettempdir(), "embeddings.context")

        with Embeddings() as embeddings:
            embeddings.index(self.data)
            embeddings.save(index)

        with Embeddings().load(index) as embeddings:
            uid = embeddings.search(self.data[4], 1)[0][0]
            self.assertEqual(uid, 4)

    def testDefaults(self):
        """
        Test default configuration
        """

        # Run index with no config which will fall back to default configuration
        embeddings = Embeddings()
        embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        self.assertEqual(embeddings.count(), 6)

    def testDelete(self):
        """
        Test delete
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Delete best match
        self.embeddings.delete([4])

        # Search for best match
        uid = self.embeddings.search("feel good story", 1)[0][0]

        self.assertEqual(self.embeddings.count(), 5)
        self.assertEqual(uid, 5)

    def testDeleteIds(self):
        """
        Test delete with content disabled finds ids with a single pass over the index ids
        """

        # Create a keyword index with content disabled
        embeddings = Embeddings({"keyword": True})
        embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Delete a repeated id and an unknown id while counting the passes over the index ids
        with patch.object(IndexIds, "__iter__", autospec=True, side_effect=IndexIds.__iter__) as scan:
            deleted = embeddings.delete([4, 1, 4, 100])

        self.assertEqual(scan.call_count, 1)
        self.assertEqual(deleted, [1, 4])
        self.assertEqual(embeddings.count(), 4)
        self.assertEqual(embeddings.search("lottery ticket", 1), [])

    def testDense(self):
        """
        Test dense alias
        """

        # Dense flag is an alias for path
        embeddings = Embeddings(dense="sentence-transformers/nli-mpnet-base-v2")
        embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        self.assertEqual(embeddings.count(), 6)

    def testDissimilar(self):
        """
        Test dissimilar search
        """

        for ann in ["faiss", "numpy", "torch"]:
            # Index data
            embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "backend": ann})
            embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            # Search for least similar match
            uid = embeddings.search("-lottery ticket", 1)[0][0]
            self.assertEqual(uid, 3)

        # Dissimilar search returns results in reverse order with a score of 1 - similarity
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])
        similar = self.embeddings.similarity("lottery ticket", self.data)
        results = self.embeddings.search("-lottery ticket", 10)
        self.assertEqual([uid for uid, _ in results], [uid for uid, _ in reversed(similar)])
        self.assertTrue(np.allclose([score for _, score in results], [1 - score for _, score in reversed(similar)]))

        # Batch search with similar and dissimilar queries
        results = self.embeddings.batchsearch(["lottery ticket", "-lottery ticket"], 1)
        self.assertEqual([r[0][0] for r in results], [4, 3])

        # Escaped hyphens and hyphens followed by a space are searched as-is
        for query, text in [("\\-lottery ticket", "-lottery ticket"), ("- lottery ticket", "- lottery ticket")]:
            uid = self.embeddings.search(query, 1)[0][0]
            self.assertEqual(uid, self.embeddings.similarity(text, self.data)[0][0])

        # Dissimilar search with SQL
        embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "content": True})
        embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])
        result = embeddings.search("select id from txtai where similar('-lottery ticket') limit 1")[0]
        self.assertEqual(result["id"], "3")

        # Dissimilar search is only supported with dense indexes
        for config in [{"keyword": True}, {"path": "sentence-transformers/nli-mpnet-base-v2", "hybrid": True}]:
            embeddings = Embeddings(config)
            embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])
            with self.assertRaises(ValueError):
                embeddings.search("-lottery ticket", 1)

        # Dissimilar search is not supported with scalar quantization
        embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "quantize": 1})
        embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])
        with self.assertRaises(ValueError):
            embeddings.search("-lottery ticket", 1)

    def testDissimilarDelete(self):
        """
        Test dissimilar search skips deleted rows
        """

        # Rows ordered by similarity to the query vector [1, 0]
        vectors = {"query": [1.0, 0.0], "same": [1.0, 0.0], "close": [0.8, 0.6], "unrelated": [0.0, 1.0], "far": [-0.6, 0.8]}
        rows = list(vectors)[1:]

        for ann in ["faiss", "ggml", "numpy", "torch"]:
            for content in [False, True]:
                with self.subTest(ann=ann, content=content):
                    embeddings = Embeddings(
                        {
                            "method": "external",
                            "transform": lambda data: np.array([vectors[x] for x in data], dtype=np.float32),
                            "backend": ann,
                            "content": content,
                        }
                    )
                    embeddings.index([(x, x, None) for x in rows])
                    embeddings.delete(["far"])

                    # A row unrelated to the query has the same index score as a deleted row and must be kept
                    results = [r["id"] if content else r[0] for r in embeddings.search("-query", 2)]
                    self.assertEqual(results, ["unrelated", "close"])

                    # Deleted rows must not count towards the limit
                    embeddings.delete(["unrelated"])
                    results = [r["id"] if content else r[0] for r in embeddings.search("-query", 1)]
                    self.assertEqual(results, ["close"])

                    if content:
                        results = embeddings.search("select id from txtai where similar('-query', 1)")
                        self.assertEqual(results, [{"id": "close"}])

    def testDocuments(self):
        """
        Test Documents handles empty queues and closing cleanly
        """

        # Empty queue can be iterated and closed cleanly
        docs = Documents()
        self.assertEqual(list(docs), [])
        docs.close()

        # Closing closes the temporary file handle before removing it
        docs.add([(0, "first", None)])
        handle = docs.documents
        docs.close()
        self.assertTrue(handle.closed)
        self.assertFalse(os.path.exists(handle.name))
        docs.close()

    def testEmpty(self):
        """
        Test empty index
        """

        # Test search against empty index
        embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2"})
        self.assertEqual(embeddings.search("test"), [])

        # Test index with no data
        embeddings.index([])
        self.assertIsNone(embeddings.ann)

        # Test upsert with no data
        embeddings.index([(0, "this is a test", None)])
        embeddings.upsert([])
        self.assertIsNotNone(embeddings.ann)

    def testEmptyBatch(self):
        """
        Test batch search and similarity calls with no queries or no data
        """

        embeddings = Embeddings({"path": "sentence-transformers/all-MiniLM-L6-v2"})
        embeddings.index([(0, "this is a test", None), (1, "another document", None)])

        self.assertEqual(embeddings.batchsearch([]), [])
        self.assertEqual(embeddings.batchsimilarity([], ["test"]), [])
        self.assertEqual(embeddings.batchsimilarity(["test"], []), [[]])
        self.assertEqual(embeddings.similarity("test", []), [])

    def testEmptySave(self):
        """
        Test saving an empty index
        """

        for content in [False, True]:
            # Keyword index, no data ever indexed
            embeddings = Embeddings({"keyword": True, "content": content})
            embeddings.index([])

            # Generate temp file path
            index = os.path.join(tempfile.gettempdir(), f"embeddings.emptysave.{content}")

            # Test save/load
            embeddings.save(index)
            embeddings.load(index)

            # Validate index is still empty
            self.assertEqual(embeddings.count(), 0)
            self.assertEqual(embeddings.search("test"), [])

    def testEmptyString(self):
        """
        Test empty string indexing
        """

        # Test empty string
        self.embeddings.index([(0, "", None)])
        self.assertTrue(self.embeddings.search("test"))

        # Test empty string with dict
        self.embeddings.index([(0, {"text": ""}, None)])
        self.assertTrue(self.embeddings.search("test"))

    @patch("txtai.embeddings.index.indexes.Documents", wraps=Documents)
    def testEmptySubindexBatch(self, documents):
        """
        Test a first batch with no subindex documents followed by a batch with data
        """

        with Embeddings({"keyword": True, "content": True, "batch": 1, "indexes": {"terms": {"keyword": True}}}) as embeddings:
            # First batch has no text, so nothing is queued for the subindexes
            embeddings.index([{"id": 0, "title": "no text"}, {"id": 1, "text": "apple"}])

            # Both batches share one documents queue, no temporary file is left behind
            self.assertEqual(documents.call_count, 1)
            self.assertEqual(embeddings.search("select id from txtai where similar('apple', 'terms')")[0]["id"], "1")

    def testEmptySubindexes(self):
        """
        Test empty index and upsert with subindexes
        """

        with Embeddings({"keyword": True, "indexes": {"terms": {"keyword": True}}}) as embeddings:
            # Test index with no data
            embeddings.index([])
            self.assertEqual(embeddings.search("apple", index="terms"), [])

            # Test upsert with no data
            embeddings.upsert(["apple"])
            embeddings.upsert([])
            self.assertEqual(embeddings.search("apple", index="terms")[0][0], 0)

            # Test index with no data clears the subindex
            embeddings.index([])
            self.assertEqual(embeddings.indexes.terms.count(), 0)
            self.assertEqual(embeddings.search("apple", index="terms"), [])

    def testExplainNegative(self):
        """
        Test explain token importance when a masked text has a negative similarity
        """

        vectors = {"query": [1.0, 0.0], "bright sky": [0.6, 0.8], "sky": [-0.8, 0.6], "bright": [0.0, 1.0]}

        def transform(data):
            return [np.array(vectors[text], dtype=np.float32) for text in data]

        embeddings = Embeddings({"method": "external", "transform": transform})

        # Removing "bright" drops similarity from 0.6 to -0.8, removing "sky" drops similarity from 0.6 to 0.0
        tokens = embeddings.explain("query", ["bright sky"])[0]["tokens"]
        self.assertEqual([token for token, _ in tokens], ["bright", "sky"])
        self.assertTrue(np.allclose([score for _, score in tokens], [1.4, 0.6]))

    def testExplainObjects(self):
        """
        Test explain returns results without text unchanged
        """

        vectors = {"query": [1.0, 0.0], "bright sky": [0.6, 0.8], "sky": [0.0, 1.0], "bright": [0.8, 0.6], b"object": [0.8, 0.6]}

        def transform(data):
            return [np.array(vectors[x], dtype=np.float32) for x in data]

        with Embeddings({"method": "external", "transform": transform, "content": True, "objects": True}) as embeddings:
            embeddings.index([{"id": "text", "text": "bright sky"}, {"id": "object", "object": b"object"}])

            # The best match only has an object
            results = embeddings.explain("query")
            self.assertEqual([result["id"] for result in results], ["object", "text"])

            self.assertEqual(results[0], embeddings.search("query", 1)[0])
            self.assertEqual([token for token, _ in results[1]["tokens"]], ["bright", "sky"])

    def testExplainTokenize(self):
        """
        Test explain prepares masked text the same way as the full text
        """

        vectors = {"query": [1.0, 0.0], "bright sky": [0.6, 0.8], "sky": [0.0, 1.0], "bright": [0.8, 0.6]}

        def transform(data):
            return [np.array(vectors[text], dtype=np.float32) for text in data]

        # String tokenization lowercases text and removes stop words
        embeddings = Embeddings({"method": "external", "transform": transform, "tokenize": True})

        # "The" is removed by tokenization, masking it doesn't change the text the model sees
        tokens = embeddings.explain("query", ["The Bright sky"])[0]["tokens"]
        self.assertEqual([token for token, _ in tokens], ["The", "Bright", "sky"])
        self.assertTrue(np.allclose([score for _, score in tokens], [0.0, 0.6, -0.2]))

    def testExternal(self):
        """
        Test embeddings backed by external vectors
        """

        def transform(data):
            embeddings = []
            for text in data:
                # Create dummy embedding using sum and mean of character ordinals
                ordinals = [ord(c) for c in text]
                embeddings.append(np.array([sum(ordinals), np.mean(ordinals)]))

            return embeddings

        # Index data using simple embeddings transform method
        embeddings = Embeddings({"method": "external", "transform": transform})
        embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Run search
        uid = embeddings.search(self.data[4], 1)[0][0]
        self.assertEqual(uid, 4)

    def testExternalOptions(self):
        """
        Test external vectors with keyword=True and defaults=False
        """

        def transform(texts):
            return np.array([[1.0, 0.0] if "cat" in text else [0.0, 1.0] for text in texts], dtype=np.float32)

        data = ["the cat sat", "a dog barked"]

        # keyword=True disables the default model
        embeddings = Embeddings({"method": "external", "transform": transform, "keyword": True})
        embeddings.index([(uid, text, None) for uid, text in enumerate(data)])

        # Run search
        uid = embeddings.search(data[0], 1)[0][0]
        self.assertEqual(uid, 0)

        # Test with no transform function
        data = np.random.rand(5, 10).astype(np.float32)

        # defaults=False disables the default model
        embeddings = Embeddings({"method": "external", "defaults": False})
        embeddings.index([(uid, row, None) for uid, row in enumerate(data)])

        # Run search
        uid = embeddings.search(data[4], 1)[0][0]
        self.assertEqual(uid, 4)

    def testExternalPrecomputed(self):
        """
        Test embeddings backed by external pre-computed vectors
        """

        # Test with no transform function
        data = np.random.rand(5, 10).astype(np.float32)

        embeddings = Embeddings({"method": "external"})
        embeddings.index([(uid, row, None) for uid, row in enumerate(data)])

        # Run search
        uid = embeddings.search(data[4], 1)[0][0]
        self.assertEqual(uid, 4)

        # Precomputed query scores are cosine similarities
        score = embeddings.search(data[4] * 10, 1)[0][1]
        self.assertAlmostEqual(score, 1.0, places=5)

    def testExternalPrecomputedScore(self):
        """
        Test similarity with external pre-computed vectors is unchanged by positive scaling
        """

        embeddings = Embeddings({"method": "external"})

        query = np.array([1.0, 1.0], dtype=np.float32)
        data = np.array([[3.0, 4.0], [2.0, 1.0], [1.0, 0.0]], dtype=np.float32)

        # Scaling a candidate vector doesn't change its direction, so the ranking must not change
        for rows in [data, data * np.array([[1.0], [10.0], [1.0]], dtype=np.float32)]:
            results = embeddings.similarity(query, list(rows))
            self.assertEqual([uid for uid, _ in results], [0, 1, 2])
            self.assertTrue(np.allclose([score for _, score in results], [0.989949, 0.948683, 0.707107]))

    def testHybrid(self):
        """
        Test hybrid search
        """

        # Build data array
        data = [(uid, text, None) for uid, text in enumerate(self.data)]

        # Index data with sparse + dense vectors
        embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "hybrid": True})
        embeddings.index(data)

        # Run search
        uid = embeddings.search("feel good story", 1)[0][0]
        self.assertEqual(uid, 4)

        # Generate temp file path
        index = os.path.join(tempfile.gettempdir(), "embeddings.hybrid")

        # Test load/save
        embeddings.save(index)
        embeddings.load(index)

        # Run search
        uid = embeddings.search("feel good story", 1)[0][0]
        self.assertEqual(uid, 4)

        # Index data with sparse + dense vectors and unnormalized scores
        embeddings.config["scoring"]["normalize"] = False
        embeddings.index(data)

        # Run search
        uid = embeddings.search("feel good story", 1)[0][0]
        self.assertEqual(uid, 4)

        # Index data with sparse + dense vectors and bb25 normalization
        embeddings.config["scoring"]["normalize"] = "bb25"
        embeddings.index(data)

        # Run search
        uid = embeddings.search("canada intact iceberg a", 1)[0][0]
        self.assertEqual(uid, 1)

        # Test upsert
        data[0] = (0, "Feel good story: baby panda born", None)
        embeddings.upsert([data[0]])

        uid = embeddings.search("feel good story", 1)[0][0]
        self.assertEqual(uid, 0)

    def testIds(self):
        """
        Test legacy config ids loading
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Generate temp file path
        index = os.path.join(tempfile.gettempdir(), "embeddings.ids")

        # Save index
        self.embeddings.save(index)

        # Set ids on config to simulate legacy ids format
        with open(f"{index}/config.json", "r", encoding="utf-8") as handle:
            config = json.load(handle)
            config["ids"] = list(range(len(self.data)))

        with open(f"{index}/config.json", "w", encoding="utf-8") as handle:
            json.dump(config, handle, default=str, indent=2)

        # Reload index
        self.embeddings.load(index)

        # Run search
        uid = self.embeddings.search("feel good story", 1)[0][0]
        self.assertEqual(uid, 4)

        # Check that ids is not in config
        self.assertTrue("ids" not in self.embeddings.config)

    @patch.dict(os.environ, {"ALLOW_PICKLE": "True"})
    def testIdsPickle(self):
        """
        Test legacy pickle ids
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Generate temp file path
        index = os.path.join(tempfile.gettempdir(), "embeddings.idspickle")

        # Save index
        self.embeddings.save(index)

        # Create ids as pickle
        path = os.path.join(tempfile.gettempdir(), "embeddings.idspickle", "ids")
        serializer = SerializeFactory.create("pickle", allowpickle=True)
        serializer.save(self.embeddings.ids.ids, path)

        with self.assertWarns(RuntimeWarning):
            self.embeddings.load(index)

        # Run search
        uid = self.embeddings.search("feel good story", 1)[0][0]
        self.assertEqual(uid, 4)

    def testIndex(self):
        """
        Test index
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Search for best match
        uid = self.embeddings.search("feel good story", 1)[0][0]

        self.assertEqual(uid, 4)

    def testKeyword(self):
        """
        Test keyword only (sparse) search
        """

        # Build data array
        data = [(uid, text, None) for uid, text in enumerate(self.data)]

        # Index data with sparse keyword vectors
        embeddings = Embeddings({"keyword": True})
        embeddings.index(data)

        # Run search
        uid = embeddings.search("lottery ticket", 1)[0][0]
        self.assertEqual(uid, 4)

        # Test count method
        self.assertEqual(embeddings.count(), len(data))

        # Generate temp file path
        index = os.path.join(tempfile.gettempdir(), "embeddings.keyword")

        # Test load/save
        embeddings.save(index)
        embeddings.load(index)

        # Run search
        uid = embeddings.search("lottery ticket", 1)[0][0]
        self.assertEqual(uid, 4)

        # Update data
        data[0] = (0, "Feel good story: baby panda born", None)
        embeddings.upsert([data[0]])

        # Search for best match
        uid = embeddings.search("feel good story", 1)[0][0]
        self.assertEqual(uid, 0)

    def testLimitBindParameter(self):
        """
        Test a LIMIT bind parameter in a content SQL query
        """

        embeddings = Embeddings({"keyword": True, "content": True})
        embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # A ":n" LIMIT bind parameter must not crash on the candidate-count parse (str vs int)
        results = embeddings.search("select id from txtai order by id limit :n", parameters={"n": 2})
        self.assertEqual(len(results), 2)

        # A plain integer limit still works
        self.assertEqual(len(embeddings.search("select id from txtai order by id limit 3")), 3)

        # A bound limit sets the number of similar() candidates, the same as a literal limit
        embeddings.index([(uid, "apple " + "pie " * uid, None) for uid in range(10)])
        query = "select id from txtai where similar('apple') limit :n"
        self.assertEqual(len(embeddings.search(query, parameters={"n": 5})), 5)
        self.assertEqual(len(embeddings.search(query, parameters={"n": "5"})), 5)

        # Each query in a batch resolves its own bound limit
        results = embeddings.batchsearch([query, query], parameters=[{"n": 2}, {"n": 5}])
        self.assertEqual([len(result) for result in results], [2, 5])

    def testLimitZero(self):
        """
        Test that a computed limit of 0 (e.g. remaining page slots or a quota) returns no results instead of
        falling back to the default
        """

        data = [(0, "apple pie recipe", None), (1, "apple cake recipe", None), (2, "banana bread", None)]

        embeddings = Embeddings({"keyword": True, "content": True})
        embeddings.index(data)

        # A limit that evaluates to 0 must return no results, not silently fall back to the default
        self.assertEqual(embeddings.search("select id from txtai where similar('apple')", 0), [])
        self.assertEqual(embeddings.batchsearch(["select id from txtai where similar('apple')"], 0), [[]])

        # Omitting limit still uses the documented default and finds both apple matches
        self.assertEqual(len(embeddings.search("select id from txtai where similar('apple')")), 2)

        # Dense and hybrid indexes also return no results for a limit of 0
        for config in [{"path": "sentence-transformers/nli-mpnet-base-v2"}, {"path": "sentence-transformers/nli-mpnet-base-v2", "hybrid": True}]:
            embeddings = Embeddings({**config, "content": True})
            embeddings.index(data)

            self.assertEqual(embeddings.search("apple", 0), [])
            self.assertEqual(embeddings.search("select id from txtai where similar('apple')", 0), [])
            self.assertEqual(embeddings.batchsearch(["apple", "banana"], 0), [[], []])

    def testNoneText(self):
        """
        Test dict documents where the text field is present but set to None
        """

        # None text mixed with real text
        self.embeddings.index([(0, {"text": "alpha content"}, None), (1, {"text": None}, None), (2, {"text": "gamma content"}, None)])

        # Only the two documents with real text should be indexed
        self.assertEqual(self.embeddings.count(), 2)
        self.assertEqual(self.embeddings.search("alpha content", 1)[0][0], 0)
        self.assertEqual(self.embeddings.search("gamma content", 1)[0][0], 2)

    def testNoneTextObject(self):
        """
        Test dict documents where the text field is set to None and an object is set
        """

        def transform(data):
            # Dummy embedding per input using sum and mean of byte values
            embeddings = []
            for x in data:
                values = list(x if isinstance(x, bytes) else x.encode())
                embeddings.append([sum(values), sum(values) / len(values)])

            return np.array(embeddings, dtype=np.float32)

        # Graph and scoring are tested separately, graph edge inference doesn't support object queries with scoring
        for config in [{"graph": {"approximate": False}}, {"scoring": {"method": "bm25", "terms": True}}]:
            embeddings = Embeddings(method="external", transform=transform, content=True, backend="numpy", **config)
            embeddings.index(
                [
                    ("d0", {"text": "alpha content"}, None),
                    ("d1", {"text": None, "object": b"objbytes"}, None),
                    ("d2", {"text": "gamma content"}, None),
                ]
            )

            # The object document is vectorized and kept with its own id everywhere
            self.assertEqual(embeddings.ann.count(), 3)
            self.assertEqual(embeddings.count(), 3)
            self.assertEqual(
                embeddings.search("select indexid, id, text from txtai", 10),
                [
                    {"indexid": 0, "id": "d0", "text": "alpha content"},
                    {"indexid": 1, "id": "d1", "text": None},
                    {"indexid": 2, "id": "d2", "text": "gamma content"},
                ],
            )

            # Vectors, database rows and search results should all line up
            self.assertEqual(embeddings.search("select id from txtai where similar('alpha content')", 1), [{"id": "d0"}])
            self.assertEqual(embeddings.search("select id from txtai where similar('gamma content')", 1), [{"id": "d2"}])

            if embeddings.graph:
                self.assertEqual([embeddings.graph.attribute(node, "id") for node in range(3)], ["d0", "d1", "d2"])
            else:
                self.assertEqual(embeddings.scoring.search("gamma", 1)[0][0], 2)

    def testNoneTextTuple(self):
        """
        Test that a missing tuple value doesn't shift keyword ids within or across batches
        """

        for batch in (2, 1024):
            with self.subTest(batch=batch), Embeddings(keyword=True, batch=batch) as embeddings:
                embeddings.index([("a", None, None), ("b", "solar panel", None), ("c", "lunar eclipse", None)])
                self.assertEqual(embeddings.search("solar", 1)[0][0], "b")
                self.assertEqual(embeddings.search("lunar", 1)[0][0], "c")

                embeddings.upsert([("a", "new words", None)])
                self.assertEqual(embeddings.search("solar", 1)[0][0], "b")
                self.assertEqual(embeddings.search("new", 1)[0][0], "a")

    def testNonPositiveLimit(self):
        """Nonpositive search limits return no matches in single and batched queries."""

        embeddings = Embeddings({"keyword": True})
        self.addCleanup(embeddings.close)
        embeddings.index([(0, "apple pie", None), (1, "apple cake", None), (2, "berry pie", None)])

        self.assertEqual(len(embeddings.search("apple", 2)), 2)
        for limit in (0, -1):
            self.assertEqual(embeddings.search("apple", limit), [])
            self.assertEqual(embeddings.batchsearch(["apple", "pie"], limit), [[], []])

    def testOffset(self):
        """
        Test an OFFSET clause with a similar clause
        """

        # Longer documents score lower, which sorts the results by id
        embeddings = Embeddings({"keyword": True, "content": True})
        embeddings.index([(uid, "apple " + "pie " * uid, None) for uid in range(10)])

        # First page
        results = embeddings.search("select id from txtai where similar('apple') limit 3")
        self.assertEqual([x["id"] for x in results], ["0", "1", "2"])

        # Second page must not be empty
        results = embeddings.search("select id from txtai where similar('apple') limit 3 offset 3")
        self.assertEqual([x["id"] for x in results], ["3", "4", "5"])

        # An explicit ORDER BY score DESC pages the same way
        results = embeddings.search("select id from txtai where similar('apple') ORDER BY score DESC limit 3 offset 3")
        self.assertEqual([x["id"] for x in results], ["3", "4", "5"])

        # Selecting the score column pages the same way
        results = embeddings.search("select id, score from txtai where similar('apple') limit 3 offset 3")
        self.assertEqual([x["id"] for x in results], ["3", "4", "5"])

        # A tie-breaker after score DESC pages the same way
        results = embeddings.search("select id from txtai where similar('apple') order by score desc, id limit 3 offset 3")
        self.assertEqual([x["id"] for x in results], ["3", "4", "5"])

        # NULLS LAST after score DESC pages the same way
        results = embeddings.search("select id from txtai where similar('apple') order by score desc nulls last limit 3 offset 3")
        self.assertEqual([x["id"] for x in results], ["3", "4", "5"])

        # Bind parameter offsets add their bound value to the number of candidates
        results = embeddings.search("select id from txtai where similar('apple') limit 3 offset :n", parameters={"n": 0})
        self.assertEqual([x["id"] for x in results], ["0", "1", "2"])

        results = embeddings.search("select id from txtai where similar('apple') limit 3 offset :n", parameters={"n": 3})
        self.assertEqual([x["id"] for x in results], ["3", "4", "5"])

        results = embeddings.search("select id from txtai where similar('apple') limit :l offset :o", parameters={"l": 3, "o": 6})
        self.assertEqual([x["id"] for x in results], ["6", "7", "8"])

        # Each query in a batch gets its own page
        queries = [f"select id from txtai where similar('apple') limit 3{offset}" for offset in [" offset 3", " offset 6", ""]]
        results = embeddings.batchsearch(queries)
        self.assertEqual([[x["id"] for x in result] for result in results], [["3", "4", "5"], ["6", "7", "8"], ["0", "1", "2"]])

    def testOffsetOrderBy(self):
        """
        Test an OFFSET clause with a similar clause and an ORDER BY other than score DESC
        """

        embeddings = Embeddings({"keyword": True, "content": True})
        embeddings.index([(uid, {"text": "apple " + "pie " * uid, "n": uid}, None) for uid in range(40)])

        # Every page sorts the same 30 candidates, the default of 10x the query limit
        for orderby in ["n desc", "n desc, score desc", "score asc"]:
            query = f"select n from txtai where similar('apple') and n >= 0 order by {orderby} limit 3"
            self.assertEqual([x["n"] for x in embeddings.search(query)], [29, 28, 27])
            self.assertEqual([x["n"] for x in embeddings.search(f"{query} offset 3")], [26, 25, 24])

        # A select alias named score replaces the similarity score in the order
        for select, orderby in [("n as score", " order by score desc"), ("n as score", ""), ("n score", ""), ('n as "score"', "")]:
            query = f"select {select} from txtai where similar('apple') and n >= 0{orderby} limit 3"
            self.assertEqual([x["score"] for x in embeddings.search(query)], [29, 28, 27])
            self.assertEqual([x["score"] for x in embeddings.search(f"{query} offset 3")], [26, 25, 24])

    def testQuantize(self):
        """
        Test scalar quantization
        """

        for ann in ["faiss", "numpy", "torch"]:
            # Index data with 1-bit scalar quantization
            embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "quantize": 1, "backend": ann})
            embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            # Search for best match
            uid = embeddings.search("feel good story", 1)[0][0]
            self.assertEqual(uid, 4)

    def testQuantizeReducer(self):
        """
        Test scalar quantization with principal components removed is not supported
        """

        embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "pca": 1, "quantize": 1})
        with self.assertRaisesRegex(ValueError, "requires floating point embeddings"):
            embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

    def testReducer(self):
        """
        Test reducer model
        """

        # Test model with single PCA component
        data = np.random.rand(5, 5).astype(np.float32)
        reducer = Reducer(data, 1)

        # Generate query and keep original data to ensure it changes
        query = np.random.rand(1, 5).astype(np.float32)
        original = query.copy()

        # Run test
        reducer(query)
        self.assertFalse(np.array_equal(query, original))

        # Test that reduced vectors are normalized
        self.assertTrue(np.allclose(np.linalg.norm(query, axis=1), 1.0))

        # Test model with multiple PCA components
        reducer = Reducer(data, 3)

        # Generate query and keep original data to ensure it changes
        query = np.random.rand(5).astype(np.float32)
        original = query.copy()

        # Run test
        reducer(query)
        self.assertFalse(np.array_equal(query, original))
        self.assertAlmostEqual(np.linalg.norm(query), 1.0, places=5)

        # Test that a batch of reduced vectors is normalized
        batch = np.random.rand(3, 5).astype(np.float32)
        reducer(batch)
        self.assertTrue(np.allclose(np.linalg.norm(batch, axis=1), 1.0))

        # Test that a zero vector stays a zero vector
        query = np.zeros(5, dtype=np.float32)
        reducer(query)
        self.assertTrue(np.array_equal(query, np.zeros(5, dtype=np.float32)))

        # Test that vectors fully removed by the model stay zero vectors
        reducer = Reducer(np.array([[1, 0], [1, 0], [1, 0]], dtype=np.float32), 1)

        batch = np.array([[1, 0], [0, 1], [0, 0]], dtype=np.float32)
        reducer(batch)
        self.assertTrue(np.array_equal(batch, np.array([[0, 0], [0, 1], [0, 0]], dtype=np.float32)))

        # Test that integer embeddings are not supported
        with self.assertRaisesRegex(ValueError, "requires floating point embeddings"):
            Reducer(np.array([[1, 0], [0, 1]], dtype=np.uint8), 1)

        with self.assertRaisesRegex(ValueError, "requires floating point embeddings"):
            reducer(np.array([[1, 0], [0, 1]], dtype=np.uint8))

    @patch.dict(os.environ, {"ALLOW_PICKLE": "True"})
    def testReducerLegacy(self):
        """
        Test reducer model with legacy model format
        """

        # Test model with single PCA component
        data = np.random.rand(5, 5).astype(np.float32)
        reducer = Reducer(data, 1)

        # Save legacy format
        path = os.path.join(tempfile.gettempdir(), "reducer")
        serializer = SerializeFactory.create("pickle", allowpickle=True)
        serializer.save(reducer.model, path)

        # Load legacy format
        reducer = Reducer()
        reducer.load(path)

        # Generate query and keep original data to ensure it changes
        query = np.random.rand(1, 5).astype(np.float32)
        original = query.copy()

        # Run test
        reducer(query)
        self.assertFalse(np.array_equal(query, original))

    def testReducerSearch(self):
        """
        Test that search scores are cosine similarities when principal components are removed
        """

        embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "pca": 1, "backend": "numpy"})
        embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Stored vectors are normalized
        self.assertTrue(np.allclose(np.linalg.norm(embeddings.ann.backend, axis=1), 1.0))

        # Search score for a document is equal to the cosine similarity of the query and document vectors
        uid, score = embeddings.search("feel good story", 1)[0]
        query, document = embeddings.transform("feel good story"), embeddings.transform(self.data[uid])
        self.assertAlmostEqual(score, float(query.dot(document) / (np.linalg.norm(query) * np.linalg.norm(document))), places=5)

    def testReindexMissingObject(self):
        """
        Test that a section without a stored object keeps its index id on reindex
        """

        def transform(data):
            return np.array([[x == "solar panel", x == "lunar eclipse", x is None] for x in data], dtype=np.float32)

        for config in [{"keyword": True}, {"transform": transform}, {"defaults": False, "indexes": {"keyword": {"keyword": True}}}]:
            with self.subTest(config=config), Embeddings(content=True, keyword=True) as embeddings:
                embeddings.index([("a", b"object"), ("b", "solar panel"), ("c", "lunar eclipse")])
                embeddings.reindex(config)
                self.assertEqual(embeddings.search("solar panel", 1)[0]["id"], "b")
                self.assertEqual(embeddings.search("lunar eclipse", 1)[0]["id"], "c")

    def testReindexMissingText(self):
        """
        Test that reindex doesn't silently shift dense vectors when an object wasn't stored
        """

        with Embeddings(content=True, keyword=True) as embeddings:
            embeddings.index([("a", b"object"), ("b", "solar panel")])
            with self.assertRaises(TypeError):
                embeddings.reindex(path="sentence-transformers/all-MiniLM-L6-v2")

    def testSave(self):
        """
        Test save
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Generate temp file path
        index = os.path.join(tempfile.gettempdir(), "embeddings.base")

        self.embeddings.save(index)
        self.embeddings.load(index)

        # Search for best match
        uid = self.embeddings.search("feel good story", 1)[0][0]

        self.assertEqual(uid, 4)

        # Test offsets still work after save/load
        self.embeddings.upsert([(0, "Looking out into the dreadful abyss", None)])
        self.assertEqual(self.embeddings.count(), len(self.data))

    def testShortcuts(self):
        """
        Test embeddings creation shortcuts
        """

        tests = [
            ({"keyword": True}, ["scoring"]),
            ({"keyword": "sif"}, ["scoring"]),
            ({"sparse": True}, ["scoring"]),
            ({"dense": True}, ["ann"]),
            ({"hybrid": True}, ["ann", "scoring"]),
            ({"hybrid": "tfidf"}, ["ann", "scoring"]),
            ({"hybrid": "sparse"}, ["ann", "scoring"]),
            ({"graph": True}, ["graph"]),
        ]

        for config, checks in tests:
            embeddings = Embeddings(config)
            embeddings.index(["test"])

            for attr in checks:
                self.assertIsNotNone(getattr(embeddings, attr))

    def testSimilarCandidates(self):
        """
        Test that each similar clause keeps its own number of candidates when clauses on the same index are batched
        """

        data = ["red apple fruit", "green pear fruit", "blue car vehicle", "yellow banana fruit", "fast red sports car vehicle"]

        embeddings = Embeddings({"keyword": True, "content": True})
        embeddings.index(data)

        # A query without a candidates argument and a query that sets 1 candidate
        queries = ["select id from txtai where similar('fruit')", "select id from txtai where similar('vehicle', 1)"]
        alone = [sorted(x["id"] for x in embeddings.search(query, 3)) for query in queries]
        self.assertEqual(alone, [["0", "1", "3"], ["2"]])

        # Batching the queries must not change the results of either query
        batch = [sorted(x["id"] for x in result) for result in embeddings.batchsearch(queries, 3)]
        self.assertEqual(batch, alone)

        # Same with both clauses in one query
        results = embeddings.search("select id from txtai where similar('fruit') or similar('vehicle', 1)", 10)
        self.assertEqual(sorted(x["id"] for x in results), ["0", "1", "2", "3"])

        results = embeddings.search("select id from txtai where similar('fruit', 1) or similar('vehicle')", 10)
        self.assertEqual(len([x for x in results if "fruit" in data[int(x["id"])]]), 1)

    def testSimilarDottedIndex(self):
        """
        Test that dotted numeric subindex names are not parsed as hybrid score weights
        """

        embeddings = Embeddings({"content": True, "defaults": False, "indexes": {"1.0.0": {"keyword": True}, "2026.12.23": {"keyword": True}}})
        embeddings.index(["red apple fruit", "blue car vehicle"])

        # Subindex names with multiple dots must resolve as target indexes, not weights
        for name in ("1.0.0", "2026.12.23"):
            with self.subTest(index=name):
                results = embeddings.search(f"select id from txtai where similar('apple', '{name}')", 2)
                self.assertEqual([x["id"] for x in results], ["0"])

        # Candidates and weights alongside a dotted numeric subindex name still work
        results = embeddings.search("select id from txtai where similar('apple', 0.5, '1.0.0', 1)", 2)
        self.assertEqual([x["id"] for x in results], ["0"])

        embeddings.close()

    def testSimilarity(self):
        """
        Test similarity
        """

        # Get best matching id
        uid = self.embeddings.similarity("feel good story", self.data)[0][0]

        self.assertEqual(uid, 4)

    def testSparse(self):
        """
        Test sparse vector search
        """

        # Build data array
        data = [(uid, text, None) for uid, text in enumerate(self.data)]

        # Index data with sparse vectors
        embeddings = Embeddings({"sparse": "sparse-encoder-testing/splade-bert-tiny-nq"})
        embeddings.index(data)

        # Run search
        uid = embeddings.search("lottery ticket", 1)[0][0]
        self.assertEqual(uid, 4)

        # Test count method
        self.assertEqual(embeddings.count(), len(data))

        # Generate temp file path
        index = os.path.join(tempfile.gettempdir(), "embeddings.sparse")

        # Test load/save
        embeddings.save(index)
        embeddings.load(index)

        # Run search
        uid = embeddings.search("lottery ticket", 1)[0][0]
        self.assertEqual(uid, 4)

        # Test similarity
        uid = embeddings.similarity("lottery ticket", self.data)[0][0]
        self.assertEqual(uid, 4)

        # Update data
        data[0] = (0, "Feel good story: baby panda born", None)
        embeddings.upsert([data[0]])

        # Search for best match
        uid = embeddings.search("feel good story", 1)[0][0]
        self.assertEqual(uid, 0)

    def testSubindex(self):
        """
        Test subindex
        """

        # Build data array
        data = [(uid, text, None) for uid, text in enumerate(self.data)]

        # Disable top-level indexing and create subindex
        embeddings = Embeddings({"defaults": False, "indexes": {"index1": {"path": "sentence-transformers/nli-mpnet-base-v2"}}})
        embeddings.index(data)

        # Test transform
        self.assertEqual(embeddings.transform("feel good story").shape, (768,))
        self.assertEqual(embeddings.transform("feel good story", index="index1").shape, (768,))
        with self.assertRaises(KeyError):
            embeddings.transform("feel good story", index="index2")

        # Run search
        uid = embeddings.search("feel good story", 1)[0][0]
        self.assertEqual(uid, 4)

        # Generate temp file path
        index = os.path.join(tempfile.gettempdir(), "embeddings.subindex")

        # Test load/save
        embeddings.save(index)
        embeddings.load(index)

        # Run search
        uid = embeddings.search("feel good story", 1)[0][0]
        self.assertEqual(uid, 4)

        # Update data
        data[0] = (0, "Feel good story: baby panda born", None)
        embeddings.upsert([data[0]])

        # Search for best match
        uid = embeddings.search("feel good story", 10)[0][0]
        self.assertEqual(uid, 0)
        self.assertEqual(embeddings.count(), len(data))

        # Check missing text is set to id when top-level indexing is disabled
        embeddings.upsert([(embeddings.count(), {"content": "empty text"}, None)])
        uid = embeddings.search(f"{embeddings.count() - 1}", 1)[0][0]
        self.assertEqual(uid, embeddings.count() - 1)

        # Close embeddings
        embeddings.close()

        # Check documents without a vector are skipped by subindexes after a dense index is loaded
        config = {"method": "external", "content": True, "indexes": {"labels": {"keyword": True, "columns": {"text": "label"}}}}
        vector = np.array([1, 0], dtype=np.float32)
        with Embeddings(config) as embeddings:
            embeddings.index([("first", {"object": vector, "label": "red"})])
            embeddings.save(index)

        with Embeddings().load(index) as embeddings:
            embeddings.upsert([("novector", {"label": "green"}), ("second", {"object": vector, "label": "blue"})])
            self.assertEqual(embeddings.search("green", index="labels"), [])
            self.assertEqual([row["id"] for row in embeddings.search("blue", index="labels")], ["second"])

    def testSubindexNoneText(self):
        """
        Test that a missing tuple value doesn't shift subindex results without a top-level index
        """

        with Embeddings(content=True, defaults=False, indexes={"keyword": {"keyword": True}}) as embeddings:
            embeddings.index([("a", None), ("b", "solar panel"), ("c", "lunar eclipse"), ("d", "river delta")])
            self.assertEqual(embeddings.search("solar", 1)[0]["id"], "b")
            self.assertEqual(embeddings.search("river", 1)[0]["id"], "d")

            embeddings.delete(["c"])
            self.assertEqual(embeddings.search("lunar", 1), [])
            self.assertEqual(embeddings.search("solar", 1)[0]["id"], "b")

    def testSubindexUnsupported(self):
        """
        Test that upserts and deletes fail before changing any data when a subindex backend doesn't support them
        """

        embeddings = Embeddings(
            {
                "defaults": False,
                "content": True,
                "indexes": {"index1": {"path": "sentence-transformers/nli-mpnet-base-v2", "backend": "annoy"}},
            }
        )
        embeddings.index([(0, "hello world"), (1, "foo bar")])

        # Check that nothing is changed when the subindex backend can't append or delete
        rows = [{"id": "0", "text": "hello world"}, {"id": "1", "text": "foo bar"}]
        query = "select id, text from txtai order by id"

        with self.assertRaisesRegex(NotImplementedError, "is not supported by the annoy backend"):
            embeddings.upsert([(0, "brand new text"), (2, "another doc")])

        self.assertEqual(embeddings.count(), 2)
        self.assertEqual(embeddings.search(query), rows)

        with self.assertRaisesRegex(NotImplementedError, "delete is not supported by the annoy backend"):
            embeddings.delete([0])

        self.assertEqual(embeddings.count(), 2)
        self.assertEqual(embeddings.search(query), rows)

    def testSubindexVectors(self):
        """
        Test subindexes with the same model path and different vectors settings
        """

        # Build data array
        data = [(uid, text, None) for uid, text in enumerate(self.data)]

        # Subindexes share a models cache. The same model path with different vectors settings must load separate models.
        path = "neuml/colbert-bert-tiny"
        embeddings = Embeddings(
            {
                "defaults": False,
                "indexes": {
                    "index1": {"path": path, "vectors": {"muvera": {"repetitions": 1}}},
                    "index2": {"path": path, "vectors": {"muvera": {"repetitions": 2}}},
                },
            }
        )
        embeddings.index(data)

        # MUVERA output dimensions = repetitions * 2^5 * 16
        self.assertEqual(embeddings.transform("feel good story", index="index1").shape, (512,))
        self.assertEqual(embeddings.transform("feel good story", index="index2").shape, (1024,))
        self.assertEqual(embeddings.indexes["index1"].config["dimensions"], 512)
        self.assertEqual(embeddings.indexes["index2"].config["dimensions"], 1024)
        self.assertIsNot(embeddings.indexes["index1"].model.model, embeddings.indexes["index2"].model.model)

        # Close embeddings
        embeddings.close()

        # Per-encode settings share the same loaded model
        embeddings = Embeddings(
            {
                "defaults": False,
                "indexes": {
                    "index1": {"path": path, "maxlength": 32, "vectors": {"muvera": {"repetitions": 1}}},
                    "index2": {"path": path, "maxlength": 64, "vectors": {"muvera": {"repetitions": 1}}},
                },
            }
        )
        embeddings.index(data)
        self.assertIs(embeddings.indexes["index1"].model.model, embeddings.indexes["index2"].model.model)

        # Close embeddings
        embeddings.close()

    def testTerms(self):
        """
        Test extracting keyword terms from queries
        """

        embeddings = Embeddings({"keyword": True, "content": True})
        embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Plain keyword query is returned unchanged
        self.assertEqual(embeddings.terms("feel good story"), "feel good story")

        # SQL query with a similar() clause extracts its terms
        self.assertEqual(embeddings.terms("select id, text from txtai where similar('feel good story')"), "feel good story")

        # Candidates, index and weights arguments are not keyword terms
        self.assertEqual(embeddings.terms("select id, text from txtai where similar('feel good story', 10)"), "feel good story")
        self.assertEqual(embeddings.terms("select id, text from txtai where similar('feel good story', 'index1', 0.5)"), "feel good story")

        # SQL query without a similar() clause has no keyword terms (previously raised KeyError)
        self.assertEqual(embeddings.terms("select id, text from txtai where id = 1"), None)

        # Batch results stay aligned with the input queries when a query has no similar() clause
        self.assertEqual(
            embeddings.batchterms(["select id, text from txtai where id = 1", "select id, text from txtai where similar('feel good story')"]),
            [None, "feel good story"],
        )

    def testTruncate(self):
        """
        Test dimensionality truncation
        """

        # Truncate vectors to a specified number of dimensions
        embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "dimensionality": 750, "vectors": {"revision": "main"}})
        embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Search for best match
        uid = embeddings.search("feel good story", 1)[0][0]
        self.assertEqual(uid, 4)

    def testUpsert(self):
        """
        Test upsert
        """

        # Build data array
        data = [(uid, text, None) for uid, text in enumerate(self.data)]

        # Reset embeddings for test
        self.embeddings.ann = None
        self.embeddings.ids = None

        # Create an index for the list of text
        self.embeddings.upsert(data)

        # Update data
        data[0] = (0, "Feel good story: baby panda born", None)
        self.embeddings.upsert([data[0]])

        # Search for best match
        uid = self.embeddings.search("feel good story", 1)[0][0]

        self.assertEqual(uid, 0)

    @patch("os.cpu_count")
    def testWords(self, cpucount):
        """
        Test embeddings backed by word vectors
        """

        # Mock CPU count
        cpucount.return_value = 1

        # Create dataset
        data = [(x, row.split(), None) for x, row in enumerate(self.data)]

        # Create embeddings model, backed by word vectors
        embeddings = Embeddings({"path": "neuml/glove-6B-quantized", "scoring": "bm25", "pca": 3, "quantize": True})

        # Call scoring and index methods
        embeddings.score(data)
        embeddings.index(data)

        # Test search
        self.assertIsNotNone(embeddings.search("win", 1))

        # Generate temp file path
        index = os.path.join(tempfile.gettempdir(), "embeddings.wordvectors")

        # Test save/load
        embeddings.save(index)
        embeddings.load(index)

        # Test search
        self.assertIsNotNone(embeddings.search("win", 1))

    @patch("os.cpu_count")
    def testWordsUpsert(self, cpucount):
        """
        Test embeddings backed by word vectors with upserts
        """

        # Mock CPU count
        cpucount.return_value = 1

        # Create dataset
        data = [(x, row.split(), None) for x, row in enumerate(self.data)]

        # Create embeddings model, backed by word vectors
        embeddings = Embeddings({"path": "neuml/glove-6B/model.sqlite", "scoring": "bm25", "pca": 3})

        # Call scoring and index methods
        embeddings.score(data)
        embeddings.index(data)

        # Now upsert and override record
        data = [(0, "win win", None)]

        # Update scoring and run upsert
        embeddings.score(data)
        embeddings.upsert(data)

        # Test search after upsert
        uid = embeddings.search("win", 1)[0][0]
        self.assertEqual(uid, 0)
