"""
Common file database module tests
"""

import contextlib
import io
import os
import tempfile
import unittest

from unittest.mock import patch

from txtai.embeddings import Embeddings, IndexNotFoundError
from txtai.database import Embedded, RDBMS, SQLError


class Common:
    """
    Wraps common file database tests to prevent unit test discovery for this class.
    """

    class TestRDBMS(unittest.TestCase):
        """
        Embeddings with content stored in a file database tests.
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

            # Content backend
            cls.backend = None

            # Create embeddings model, backed by sentence-transformers & transformers
            cls.embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "content": cls.backend})

        @classmethod
        def tearDownClass(cls):
            """
            Cleanup data.
            """

            if cls.embeddings:
                cls.embeddings.close()

        def testArchive(self):
            """
            Test embeddings index archiving
            """

            for extension in ["tar.bz2", "tar.gz", "tar.xz", "zip"]:
                # Create an index for the list of text
                self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

                # Generate temp file path
                index = os.path.join(tempfile.gettempdir(), f"embeddings.{self.category()}.{extension}")

                self.embeddings.save(index)
                self.embeddings.load(index)

                # Search for best match
                result = self.embeddings.search("feel good story", 1)[0]

                self.assertEqual(result["text"], self.data[4])

                # Test offsets still work after save/load
                self.embeddings.upsert([(0, "Looking out into the dreadful abyss", None)])
                self.assertEqual(self.embeddings.count(), len(self.data))

        def testAutoId(self):
            """
            Test auto id generation
            """

            # Default sequence id
            embeddings = Embeddings(path="sentence-transformers/nli-mpnet-base-v2", content=self.backend)
            embeddings.index(self.data)

            result = embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], self.data[4])

            # UUID
            embeddings.config["autoid"] = "uuid4"
            embeddings.index(self.data)

            result = embeddings.search(self.data[4], 1)[0]
            self.assertEqual(len(result["id"]), 36)

        def testCast(self):
            """
            Test casting a JSON field in select, where and order by clauses
            """

            embeddings = Embeddings({"keyword": True, "content": self.backend})
            embeddings.index([{"text": text, "n": n} for text, n in zip(self.data[:3], ["10", "9", "100"])])

            # Numeric order instead of text order
            result = embeddings.search("select id, cast(n as integer) as n from txtai order by cast(n as integer)")
            self.assertEqual([(x["id"], x["n"]) for x in result], [("1", 9), ("0", 10), ("2", 100)])

            # Numeric comparison
            result = embeddings.search("select id from txtai where cast(n as integer) > 9 order by id")
            self.assertEqual([x["id"] for x in result], ["0", "2"])

        def testCastSection(self):
            """
            Test a cast in a query doesn't exclude rows without a JSON document
            """

            embeddings = Embeddings({"keyword": True, "content": self.backend})
            embeddings.index(["first", {"text": "second", "flag": 1}])

            for cast in ["cast", "CAST"]:
                result = embeddings.search(f"select text from txtai where {cast}(id as integer) = 0")
                self.assertEqual(result, [{"text": "first"}])

            embeddings.close()

        def testCheckpoint(self):
            """
            Test embeddings index checkpoints
            """

            # Checkpoint directory
            checkpoint = os.path.join(tempfile.gettempdir(), f"embeddings.{self.category()}.checkpoint")

            # Save embeddings checkpoint
            self.embeddings.index(self.data, checkpoint=checkpoint)

            # Reindex with checkpoint
            self.embeddings.index(self.data, checkpoint=checkpoint)

            # Search for best match
            result = self.embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], self.data[4])

        def testClose(self):
            """
            Test embeddings close
            """

            embeddings = None

            # Create index twice to test open/close and ensure resources are freed
            for _ in range(2):
                embeddings = Embeddings(
                    {"path": "sentence-transformers/nli-mpnet-base-v2", "scoring": {"method": "bm25", "terms": True}, "content": self.backend}
                )

                # Add record to index
                embeddings.index([(0, "Close test", None)])

                # Save index
                index = os.path.join(tempfile.gettempdir(), f"embeddings.{self.category()}.close")
                embeddings.save(index)

                # Close index
                embeddings.close()

            # Test embeddings is empty
            self.assertIsNone(embeddings.ann)
            self.assertIsNone(embeddings.database)

        def testColumns(self):
            """
            Test custom text/object columns
            """

            embeddings = Embeddings({"keyword": True, "content": self.backend, "columns": {"text": "value"}})
            data = [{"value": x} for x in self.data]
            embeddings.index([(uid, text, None) for uid, text in enumerate(data)])

            # Run search
            result = embeddings.search("lottery", 1)[0]
            self.assertEqual(result["text"], self.data[4])

        def testData(self):
            """
            Test content storage and retrieval
            """

            data = self.data + [{"date": "2021-01-01", "text": "Baby panda", "flag": 1}]

            # Create an index for the list of text
            self.embeddings.index([(uid, text, None) for uid, text in enumerate(data)])

            # Search for best match
            result = self.embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], data[-1]["text"])

        def testDelete(self):
            """
            Test delete
            """

            # Create an index for the list of text
            self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            # Delete best match
            self.embeddings.delete([4])

            # Search for best match
            result = self.embeddings.search("feel good story", 1)[0]

            self.assertEqual(self.embeddings.count(), 5)
            self.assertEqual(result["text"], self.data[5])

        def testEmpty(self):
            """
            Test empty index
            """

            # Test search against empty index
            embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "content": self.backend})
            self.assertEqual(embeddings.search("test"), [])

            # Test index with no data
            embeddings.index([])
            self.assertIsNone(embeddings.ann)

            # Test upsert with no data
            embeddings.index([(0, "this is a test", None)])
            embeddings.upsert([])
            self.assertIsNotNone(embeddings.ann)

        def testEmptyIndex(self):
            """
            Test searching an index built with no documents and content storage enabled.

            Indexing an empty list never inserts into the document database, so
            search must initialize it instead of failing on a missing connection.
            """

            embeddings = Embeddings({"keyword": True, "content": self.backend})
            embeddings.index([])

            self.assertEqual(embeddings.count(), 0)
            self.assertEqual(embeddings.search("feel good story", 1), [])
            self.assertEqual(embeddings.search("select id, text from txtai"), [])

            # Database reads, deletes and similarity searches also return empty
            # results without a connection
            self.assertEqual(embeddings.database.count(), 0)
            self.assertEqual(embeddings.delete([0]), [])
            self.assertEqual(
                embeddings.database.search("select id, text, score from txtai where similar('lottery ticket')", similarity=[[(0, 1.0)]]), []
            )

            # Search returns before opening a connection, since there is nothing to query
            self.assertIsNone(embeddings.database.cursor)

            # Index remains usable after the empty build
            embeddings.upsert([(0, self.data[4], None)])
            self.assertIsNotNone(embeddings.database.cursor)
            result = embeddings.search("lottery ticket", 1)[0]
            self.assertEqual(result["text"], self.data[4])

            embeddings.close()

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

        def testEscapedQuote(self):
            """
            Test queries with an escaped quote in a string literal
            """

            self.embeddings.index(self.data)

            # A value with a single quote is one literal, the query must not be rewritten into invalid SQL
            result = self.embeddings.search(f"SELECT text FROM txtai WHERE text = '{self.data[1].replace(chr(39), chr(39) * 2)}'", 1)

            self.assertEqual(result[0]["text"], self.data[1])

        def testEscapedQuoteSimilar(self):
            """
            Test similar queries with an escaped quote in a string literal
            """

            data = ["O'Brien signed the contract", "The Brien town council met"]

            with contextlib.closing(Embeddings(keyword=True, content=self.backend)) as embeddings:
                embeddings.index(data)

                # An escaped quote searches for the same text as a bind parameter
                result = embeddings.search("SELECT text FROM txtai WHERE similar('O''Brien')")
                self.assertEqual(result, embeddings.search("SELECT text FROM txtai WHERE similar(:query)", parameters={"query": "O'Brien"}))
                self.assertEqual(result, [{"text": data[0]}])

        def testExplain(self):
            """
            Test query explain
            """

            # Test explain with similarity
            result = self.embeddings.explain("feel good story", self.data)[0]
            self.assertEqual(result["text"], self.data[4])
            self.assertEqual(len(result.get("tokens")), 8)

        def testExplainBatch(self):
            """
            Test query explain batch
            """

            # Test explain with query
            self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            result = self.embeddings.batchexplain(["feel good story"], limit=1)[0][0]
            self.assertEqual(result["text"], self.data[4])
            self.assertEqual(len(result.get("tokens")), 8)

        def testExplainEmpty(self):
            """
            Test query explain with no filtering criteria
            """

            self.assertEqual(self.embeddings.explain("select * from txtai limit 1")[0]["id"], "0")

        def testExplainHybrid(self):
            """
            Test query explain with a hybrid index
            """

            embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "hybrid": True, "content": self.backend})
            embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            # Hybrid search score combines dense and keyword scores
            result = embeddings.explain("lottery ticket", limit=1)[0]
            self.assertEqual(result["text"], self.data[4])
            self.assertNotAlmostEqual(result["score"], embeddings.similarity("lottery ticket", [self.data[4]])[0][1], places=3)

            # Token importance is the same as when explaining the text with the dense vector model
            expected = [row for row in embeddings.explain("lottery ticket", self.data) if row["id"] == 4][0]
            for (token, score), (etoken, escore) in zip(result["tokens"], expected["tokens"]):
                self.assertEqual(token, etoken)
                self.assertAlmostEqual(score, escore, places=5)

            embeddings.close()

        def testExplainSimilarArgs(self):
            """
            Test query explain ignores extra similar clause arguments
            """

            self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            expected = self.embeddings.explain("select id, text, score from txtai where similar('feel good story')", limit=1)[0]

            # Candidates and weights are not part of the query text
            for query in ["similar('feel good story', 10)", "similar('feel good story', 0.5)"]:
                result = self.embeddings.explain(f"select id, text, score from txtai where {query}", limit=1)[0]
                self.assertEqual(result["text"], self.data[4])
                self.assertEqual(result["tokens"], expected["tokens"])

        def testExpressions(self):
            """
            Test expressions
            """

            # Test indexed expressions
            embeddings = Embeddings(
                path="sentence-transformers/nli-mpnet-base-v2",
                content=self.backend,
                expressions=[{"name": "textlength", "expression": "length(text)", "index": True}],
            )
            embeddings.index(self.data)

            result = embeddings.search("SELECT textlength FROM txtai WHERE id = 0", 1)[0]
            self.assertEqual(result["textlength"], len(self.data[0]))

        def testGenerator(self):
            """
            Test index with a generator
            """

            def documents():
                for uid, text in enumerate(self.data):
                    yield (uid, text, None)

            # Create an index for the list of text
            self.embeddings.index(documents())

            # Search for best match
            result = self.embeddings.search("feel good story", 1)[0]

            self.assertEqual(result["text"], self.data[4])

        def testHybrid(self):
            """
            Test hybrid search
            """

            # Build data array
            data = [(uid, text, None) for uid, text in enumerate(self.data)]

            # Index data with sparse + dense vectors.
            embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "hybrid": True, "content": self.backend})
            embeddings.index(data)

            # Run search
            result = embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], data[4][1])

            # Generate temp file path
            index = os.path.join(tempfile.gettempdir(), f"embeddings.{self.category()}.hybrid")

            # Test load/save
            embeddings.save(index)
            embeddings.load(index)

            # Run search
            result = embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], data[4][1])

            # Index data with sparse + dense vectors and unnormalized scores.
            embeddings.config["scoring"]["normalize"] = False
            embeddings.index(data)

            # Run search
            result = embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], data[4][1])

            # Index data with sparse + dense vectors and bb25 normalized scores
            embeddings.config["scoring"]["normalize"] = "bb25"
            embeddings.index(data)

            # Run search
            result = embeddings.search("canada intact iceberg a", 1)[0]
            self.assertEqual(result["text"], data[1][1])

            # Test upsert
            data[0] = (0, "Feel good story: baby panda born", None)
            embeddings.upsert([data[0]])

            result = embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], data[0][1])

        def testHybridWeights(self):
            """
            Test hybrid search with different similar clause weights in the same batch
            """

            queries = [
                "select id, score from txtai where similar('a day at work', 0.1)",
                "select id, score from txtai where similar('feel good story', 0.9)",
            ]

            # Test with sparse + dense vectors in the top-level index and in a subindex
            hybrid = {"path": "sentence-transformers/nli-mpnet-base-v2", "hybrid": True}
            for config in [hybrid, {"defaults": False, "indexes": {"index1": hybrid}}]:
                embeddings = Embeddings({**config, "content": self.backend})
                embeddings.index(self.data)

                # Each query in a batch must use its own weights
                batch = embeddings.batchsearch(queries, 6)
                for query, results in zip(queries, batch):
                    expected = embeddings.search(query, 6)
                    self.assertEqual([r["id"] for r in results], [r["id"] for r in expected])
                    for result, value in zip(results, expected):
                        self.assertAlmostEqual(result["score"], value["score"], places=5)

                # Cleanup connection
                embeddings.close()

        def testIndex(self):
            """
            Test index
            """

            # Create an index for the list of text
            self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            # Search for best match
            result = self.embeddings.search("feel good story", 1)[0]

            self.assertEqual(result["text"], self.data[4])

        def testIndexTokens(self):
            """
            Test index with tokens
            """

            # Create an index for the list of text
            self.embeddings.index([(uid, text.split(), None) for uid, text in enumerate(self.data)])

            # Search for best match
            result = self.embeddings.search("feel good story", 1)[0]

            self.assertEqual(result["text"], self.data[4])

        def testInfo(self):
            """
            Test info
            """

            # Create an index for the list of text
            self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.embeddings.info()

            self.assertIn("txtai", output.getvalue())

        def testInstructions(self):
            """
            Test indexing with instruction prefixes
            """

            embeddings = Embeddings(
                {
                    "path": "sentence-transformers/nli-mpnet-base-v2",
                    "content": self.backend,
                    "instructions": {"query": "query: ", "data": "passage: "},
                }
            )

            embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            # Search for best match
            result = embeddings.search("feel good story", 1)[0]

            self.assertEqual(result["text"], self.data[4])

        def testInvalidData(self):
            """
            Test invalid JSON data
            """

            # Test invalid JSON value
            with self.assertRaises(ValueError):
                self.embeddings.index([(0, {"text": "This is a test", "flag": float("NaN")}, None)])

        def testKeyword(self):
            """
            Test keyword only (sparse) search
            """

            # Build data array
            data = [(uid, text, None) for uid, text in enumerate(self.data)]

            # Index data with sparse keyword vectors
            embeddings = Embeddings({"keyword": True, "content": self.backend})
            embeddings.index(data)

            # Run search
            result = embeddings.search("lottery ticket", 1)[0]
            self.assertEqual(result["text"], data[4][1])

            # Test count method
            self.assertEqual(embeddings.count(), len(data))

            # Generate temp file path
            index = os.path.join(tempfile.gettempdir(), f"embeddings.{self.category()}.keyword")

            # Test load/save
            embeddings.save(index)
            embeddings.load(index)

            # Run search
            result = embeddings.search("lottery ticket", 1)[0]
            self.assertEqual(result["text"], data[4][1])

            # Update data
            data[0] = (0, "Feel good story: baby panda born", None)
            embeddings.upsert([data[0]])

            # Search for best match
            result = embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], data[0][1])

        def testMultiData(self):
            """
            Test indexing with multiple data types (text, documents)
            """

            embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "content": self.backend, "batch": len(self.data)})

            # Create an index using mixed data (text and documents)
            data = []
            for uid, text in enumerate(self.data):
                data.append((uid, text, None))
                data.append((uid, {"content": text}, None))

            embeddings.index(data)

            # Search for best match
            result = embeddings.search("feel good story", 1)[0]

            self.assertEqual(result["text"], self.data[4])

        def testMultiSave(self):
            """
            Test multiple successive saves
            """

            # Create an index for the list of text
            self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            # Save original index
            index = os.path.join(tempfile.gettempdir(), f"embeddings.{self.category()}.insert")
            self.embeddings.save(index)

            # Modify index
            self.embeddings.upsert([(0, "Looking out into the dreadful abyss", None)])

            # Save to a different location
            indexupdate = os.path.join(tempfile.gettempdir(), f"embeddings.{self.category()}.update")
            self.embeddings.save(indexupdate)

            # Save to same location
            self.embeddings.save(index)

            # Test all indexes match
            result = self.embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], self.data[4])

            self.embeddings.load(index)
            result = self.embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], self.data[4])

            self.embeddings.load(indexupdate)
            result = self.embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], self.data[4])

        def testNested(self):
            """
            Test querying nested JSON fields
            """

            embeddings = Embeddings({"keyword": True, "content": self.backend})
            embeddings.index(
                [
                    {"text": "first", "my field": "x", "parent": {"child element": "abc"}},
                    {"text": "second", "my field": "y", "parent": {"child element": "def"}},
                ]
            )

            result = embeddings.search("select text, [parent.child element] from txtai where [parent.child element] = 'abc'")
            self.assertEqual(result, [{"text": "first", "parent.child element": "abc"}])

            result = embeddings.search("select text from txtai where [my field] = 'y'")
            self.assertEqual(result, [{"text": "second"}])

            embeddings.close()

        def testNoIndex(self):
            """
            Test an embeddings instance with no available indexes
            """

            # Disable top-level indexing
            embeddings = Embeddings(
                {
                    "content": self.backend,
                    "defaults": False,
                }
            )
            embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            with self.assertRaises(IndexNotFoundError):
                embeddings.search("select id, text, score from txtai where similar('feel good story')")

        def testNotImplemented(self):
            """
            Test exceptions for non-implemented methods
            """

            db = RDBMS({})

            self.assertRaises(NotImplementedError, db.connect, None)
            self.assertRaises(NotImplementedError, db.getcursor)
            self.assertRaises(NotImplementedError, db.jsonprefix)
            self.assertRaises(NotImplementedError, db.jsoncolumn, None)
            self.assertRaises(NotImplementedError, db.rows)
            self.assertRaises(NotImplementedError, db.addfunctions)

            db = Embedded({})
            self.assertRaises(NotImplementedError, db.copy, None)

        def testObject(self):
            """
            Test object field
            """

            # Encode object
            embeddings = Embeddings({"defaults": False, "content": self.backend, "objects": True})
            embeddings.index([{"object": "binary data".encode("utf-8")}])

            # Decode and test extracted object
            obj = embeddings.search("select object from txtai where id = 0")[0]["object"]
            self.assertEqual(str(obj.getvalue(), "utf-8"), "binary data")

        @patch.dict(os.environ, {"ALLOW_PICKLE": "True"})
        def testPickle(self):
            """
            Test pickle configuration
            """

            embeddings = Embeddings(
                {
                    "format": "pickle",
                    "path": "sentence-transformers/nli-mpnet-base-v2",
                    "content": self.backend,
                }
            )

            embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            # Generate temp file path
            index = os.path.join(tempfile.gettempdir(), f"embeddings.{self.category()}.pickle")

            embeddings.save(index)

            # Check that config exists
            self.assertTrue(os.path.exists(os.path.join(index, "config")))

            # Check that index can be reloaded
            embeddings.load(index)
            self.assertEqual(embeddings.count(), 6)

        def testQuantize(self):
            """
            Test scalar quantization
            """

            # Index data with 1-bit scalar quantization
            embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "quantize": 1, "content": self.backend})
            embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            # Search for best match
            result = self.embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], self.data[4])

        def testQueryModel(self):
            """
            Test index
            """

            embeddings = Embeddings(
                {"path": "sentence-transformers/nli-mpnet-base-v2", "content": self.backend, "query": {"path": "neuml/t5-small-txtsql"}}
            )

            # Create an index for the list of text
            embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            # Search for best match
            result = embeddings.search("feel good story with win in text", 1)[0]

            self.assertEqual(result["text"], self.data[4])

        def testReindex(self):
            """
            Test reindex
            """

            # Create an index for the list of text
            self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            # Delete records to test indexids still match
            self.embeddings.delete(([0, 1]))

            # Reindex
            self.embeddings.reindex({"path": "sentence-transformers/nli-mpnet-base-v2"})

            # Search for best match
            result = self.embeddings.search("feel good story", 1)[0]

            self.assertEqual(result["text"], self.data[4])

        def testReindexDelete(self):
            """
            Test reindex renumbers indexids after a delete
            """

            # Index documents and delete two of them, which leaves gaps in the indexids
            embeddings = Embeddings({"keyword": True, "content": self.backend})
            embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])
            embeddings.delete([0, 2])

            # Reindex
            embeddings.reindex({"keyword": True})

            # Test indexids are sequential and still point to the same documents
            result = embeddings.search("select indexid, id from txtai order by indexid", 10)
            self.assertEqual([(row["indexid"], row["id"]) for row in result], [(0, "1"), (1, "3"), (2, "4"), (3, "5")])

            # Search for best match
            result = embeddings.search("lottery ticket", 1)[0]
            self.assertEqual(result["text"], self.data[4])

        def testReindexSave(self):
            """
            Test save to the same path after a reindex
            """

            # Generate temp file path
            index = os.path.join(tempfile.gettempdir(), f"embeddings.{self.category()}.reindex")

            # Create and save a keyword index
            embeddings = Embeddings({"keyword": True, "content": self.backend})
            embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])
            embeddings.save(index)

            # Saving over the previous terms database requires it to be closed
            embeddings.reindex({"keyword": True})
            embeddings.save(index)
            embeddings.close()

            # Search for best match
            embeddings = Embeddings()
            embeddings.load(index)
            result = embeddings.search("lottery ticket", 1)[0]
            self.assertEqual(result["text"], self.data[4])
            embeddings.close()

        def testReindexSections(self):
            """
            Test reindex keeps the text of each section when sections share an id
            """

            for column in ["text", "body"]:
                # Index multiple sections per id
                config = {"keyword": True, "columns": {"text": column}}
                embeddings = Embeddings({**config, "content": self.backend})
                embeddings.index([(uid // 2, {column: text, "section": uid}) for uid, text in enumerate(self.data)])

                # Reindex
                embeddings.reindex(config)

                # Test section text is unchanged
                results = embeddings.search("select text from txtai order by indexid", len(self.data))
                self.assertEqual([result["text"] for result in results], self.data)

                # Search for best match, this is the first of two sections
                result = embeddings.search("select id, text from txtai where similar('lottery ticket')", 1)[0]
                self.assertEqual(result["id"], "2")
                self.assertEqual(result["text"], self.data[4])

                # Release the database before the next index is created
                embeddings.close()

        def testReindexStore(self):
            """
            Test reindex when the JSON data doesn't store the text column
            """

            # Index documents and only store the title field in the JSON data
            embeddings = Embeddings({"keyword": True, "content": self.backend, "columns": {"store": ["title"]}})
            embeddings.index([{"id": uid, "text": text, "title": f"Title {uid}"} for uid, text in enumerate(self.data)])

            # Reindex
            embeddings.reindex({"keyword": True, "columns": {"store": ["title"]}})

            # Test all documents are indexed
            self.assertEqual(embeddings.count(), len(self.data))

            # Search for best match
            result = embeddings.search("select id, text, title from txtai where similar('lottery ticket')", 1)[0]
            self.assertEqual(result["text"], self.data[4])
            self.assertEqual(result["title"], "Title 4")

        def testReindexStoreText(self):
            """
            Test reindex when the JSON data doesn't store a custom text column
            """

            # Index documents with a custom text column and only store the title field in the JSON data
            config = {"keyword": True, "columns": {"text": "body", "store": ["title"]}}
            embeddings = Embeddings({**config, "content": self.backend})
            embeddings.index([{"id": uid, "body": text, "title": f"Title {uid}"} for uid, text in enumerate(self.data)])

            # Reindex
            embeddings.reindex(config)

            # Test all documents are indexed
            self.assertEqual(embeddings.count(), len(self.data))

            # Search for best match
            result = embeddings.search("select id, text, title from txtai where similar('lottery ticket')", 1)[0]
            self.assertEqual(result["text"], self.data[4])
            self.assertEqual(result["title"], "Title 4")

        def testSave(self):
            """
            Test save
            """

            # Create an index for the list of text
            self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            # Generate temp file path
            index = os.path.join(tempfile.gettempdir(), f"embeddings.{self.category()}")

            self.embeddings.save(index)
            self.embeddings.load(index)

            # Search for best match
            result = self.embeddings.search("feel good story", 1)[0]

            self.assertEqual(result["text"], self.data[4])

            # Test offsets still work after save/load
            self.embeddings.upsert([(0, "Looking out into the dreadful abyss", None)])
            self.assertEqual(self.embeddings.count(), len(self.data))

        def testSettings(self):
            """
            Test custom SQLite settings
            """

            # Index with write-ahead logging enabled
            embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "content": self.backend, "sqlite": {"wal": True}})

            # Create an index for the list of text
            embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            # Search for best match
            result = embeddings.search("feel good story", 1)[0]

            self.assertEqual(result["text"], self.data[4])

        def testSimilarAggregate(self):
            """
            Test aggregating similar() results without a GROUP BY or ORDER BY clause
            """

            embeddings = Embeddings({"keyword": True, "content": self.backend})
            embeddings.index(self.data)

            # The default score ordering can't be applied to aggregate rows
            result = embeddings.search("select count(*) as total, max(score) as best from txtai where similar('virus cases')")
            self.assertEqual(result[0]["total"], 1)
            self.assertGreater(result[0]["best"], 0)

            # Window functions don't aggregate rows, results keep the default score ordering
            result = embeddings.search("select id, count(*) over () as total from txtai where similar('wins profits work')")
            self.assertEqual([(x["id"], x["total"]) for x in result], [("5", 2), ("4", 2)])

        def testSimilarGroupBy(self):
            """
            Test grouping similar() results without an ORDER BY clause
            """

            embeddings = Embeddings({"keyword": True, "content": self.backend})
            embeddings.index([(uid, {"text": text, "flag": uid % 2}, None) for uid, text in enumerate(self.data)])

            # The default score ordering can't be applied to grouped rows
            result = embeddings.search("select flag, count(*) as total from txtai where similar('virus cases') group by flag")
            self.assertEqual([x["total"] for x in result], [1])

        def testSimilarGroupConcat(self):
            """
            Test GROUP_CONCAT similar() results without an ORDER BY clause
            """

            with contextlib.closing(Embeddings({"keyword": True, "content": self.backend})) as embeddings:
                embeddings.index(["virus one", "virus two"])

                with patch.object(embeddings.database, "execute", wraps=embeddings.database.execute) as execute:
                    result = embeddings.search("select group_concat(text) as all_text from txtai where similar('virus')")

                self.assertEqual(len(result), 1)
                self.assertEqual(set(result[0]["all_text"].split(",")), {"virus one", "virus two"})
                self.assertNotIn("ORDER BY score DESC", execute.call_args[0][1])

                # Window functions keep the default score ordering and one row per input row
                with patch.object(embeddings.database, "execute", wraps=embeddings.database.execute) as execute:
                    result = embeddings.search("select id, group_concat(text) over () as all_text from txtai where similar('virus')")

                self.assertEqual(len(result), 2)
                self.assertIn("ORDER BY score DESC", execute.call_args[0][1])

        def testSimilarAggregateOrdering(self):
            """
            Test aggregate similar() results without an ORDER BY clause
            """

            with contextlib.closing(Embeddings({"keyword": True, "content": self.backend})) as embeddings:
                embeddings.index(["virus one", "virus two"])

                with patch.object(embeddings.database, "execute", wraps=embeddings.database.execute) as execute:
                    result = embeddings.search("select count(*) as total, max(score) as best from txtai where similar('virus')")

                self.assertEqual(result[0]["total"], 2)
                self.assertNotIn("ORDER BY score DESC", execute.call_args[0][1])

                # Window functions keep the default score ordering and one row per input row
                with patch.object(embeddings.database, "execute", wraps=embeddings.database.execute) as execute:
                    result = embeddings.search("select id, count(*) over () as total from txtai where similar('virus')")

                self.assertEqual(len(result), 2)
                self.assertIn("ORDER BY score DESC", execute.call_args[0][1])

        def testSimilarMixedAggregateWindow(self):
            """
            Test aggregate detection is per call when aggregate and window expressions are mixed
            """

            with contextlib.closing(Embeddings({"keyword": True, "content": self.backend})) as embeddings:
                embeddings.index(["virus one", "virus two"])

                # Capture the reported statement without executing it. DuckDB rejects
                # sum(score) over () in this mixed query even without default ordering.
                query = "select count(*) as n, sum(score) over () as s from txtai where similar('virus')"
                with patch.object(embeddings.database, "execute", side_effect=SQLError("SQL capture")) as execute:
                    with self.assertRaises(SQLError):
                        embeddings.search(query)

                self.assertNotIn("ORDER BY score DESC", execute.call_args[0][1])

                # Execute a valid mixed form to verify the default ordering is omitted.
                with patch.object(embeddings.database, "execute", wraps=embeddings.database.execute) as execute:
                    result = embeddings.search("select count(*) as n, sum(1) over () as s from txtai where similar('virus')")

                self.assertEqual(result[0]["n"], 2)
                self.assertNotIn("ORDER BY score DESC", execute.call_args[0][1])

        def testSortMixed(self):
            """
            Test sorting and grouping by a JSON field with mixed text and document data
            """

            # Mix plain text, which has no documents table row, with a document that has a JSON field
            embeddings = Embeddings({"keyword": True, "content": self.backend})
            embeddings.index([(0, self.data[0], None), (1, {"text": self.data[1], "length": 5}, None)])

            # Sorting must not change which rows come back
            self.assertEqual(sorted(x["id"] for x in embeddings.search("select id from txtai order by length")), ["0", "1"])

            # Grouping keeps a null group for rows missing the field
            self.assertIn({"length": None, "total": 1}, embeddings.search("select length, count(*) as total from txtai group by length"))

            # Filtering on the field still drops those rows
            self.assertEqual([x["id"] for x in embeddings.search("select id from txtai where length is not null")], ["1"])

        def testSparse(self):
            """
            Test sparse vector search
            """

            # Build data array
            data = [(uid, text, None) for uid, text in enumerate(self.data)]

            # Index data with sparse vectors
            embeddings = Embeddings({"sparse": "sparse-encoder-testing/splade-bert-tiny-nq", "content": self.backend})
            embeddings.index(data)

            # Run search
            result = embeddings.search("lottery ticket", 1)[0]
            self.assertEqual(result["text"], data[4][1])

            # Test count method
            self.assertEqual(embeddings.count(), len(data))

            # Generate temp file path
            index = os.path.join(tempfile.gettempdir(), f"embeddings.{self.category()}.sparse")

            # Test load/save
            embeddings.save(index)
            embeddings.load(index)

            # Run search
            result = embeddings.search("lottery ticket", 1)[0]
            self.assertEqual(result["text"], data[4][1])

            # Update data
            data[0] = (0, "Feel good story: baby panda born", None)
            embeddings.upsert([data[0]])

            # Search for best match
            result = embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], data[0][1])

        def testSQL(self):
            """
            Test running a SQL query
            """

            # Create an index for the list of text
            self.embeddings.index([(uid, {"text": text, "length": len(text), "attribute": f"ID{uid}"}, None) for uid, text in enumerate(self.data)])

            # Test similar
            result = self.embeddings.search(
                "select text, score from txtai where similar('feel good story') group by text, score having count(*) > 0 order by score desc", 1
            )[0]
            self.assertEqual(result["text"], self.data[4])

            # Test similar with limits
            result = self.embeddings.search("select * from txtai where similar('feel good story', 1) limit 1")[0]
            self.assertEqual(result["text"], self.data[4])

            # Test similar with offset
            result = self.embeddings.search("select * from txtai where similar('feel good story') offset 1")[0]
            self.assertEqual(result["text"], self.data[5])

            # Test where
            result = self.embeddings.search("select * from txtai where text like '%iceberg%'", 1)[0]
            self.assertEqual(result["text"], self.data[1])

            # Test count
            result = self.embeddings.search("select count(*) from txtai")[0]
            self.assertEqual(list(result.values())[0], len(self.data))

            # Test columns
            result = self.embeddings.search("select id, text, length, data, entry from txtai")[0]
            self.assertEqual(sorted(result.keys()), ["data", "entry", "id", "length", "text"])

            # Test column filtering
            result = self.embeddings.search("select text from txtai where attribute = 'ID4'", 1)[0]
            self.assertEqual(result["text"], self.data[4])

            # Test SQL parse error
            with self.assertRaises(SQLError):
                self.embeddings.search("select * from txtai where bad,query")

        def testSQLBatchLimit(self):
            """
            Test each query in a batch keeps its own limit
            """

            embeddings = Embeddings({"keyword": True, "content": self.backend})
            embeddings.index([f"{word} pie" for word in ["apple", "banana", "cherry", "date", "elder", "fig"]])

            # The largest query limit must not be applied to the other queries in the batch
            queries = [
                "select id from txtai where similar('pie') limit 5",
                "select id from txtai where similar('pie')",
                "select id from txtai",
            ]
            results = embeddings.batchsearch(queries, 2)
            embeddings.close()

            self.assertEqual([len(result) for result in results], [5, 2, 2])

        def testSQLBind(self):
            """
            Test SQL statements with bind parameters
            """

            # Create an index for the list of text
            self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            # Test similar clause bind parameters
            result = self.embeddings.search("select id, text, score from txtai where similar(:x)", parameters={"x": "feel good story"})[0]
            self.assertEqual(result["text"], self.data[4])

            # Test similar clause bind and non-bind parameters
            result = self.embeddings.search("select id, text, score from txtai where similar(:x, 0.5)", parameters={"x": "feel good story"})[0]
            self.assertEqual(result["text"], self.data[4])

            # Test where filtering with bind parameters
            result = self.embeddings.search("select * from txtai where text like :x", parameters={"x": "%iceberg%"})[0]
            self.assertEqual(result["text"], self.data[1])

            # Test a bind parameter referenced more than once in the same query
            result = self.embeddings.search("select * from txtai where text like :x or text like :x", parameters={"x": "%iceberg%"})[0]
            self.assertEqual(result["text"], self.data[1])

            # Test a bind parameter followed by a non-word character
            result = self.embeddings.search("select * from txtai where text in (:x)", parameters={"x": self.data[1]})[0]
            self.assertEqual(result["text"], self.data[1])

            # Test multiple bind parameters in the same clause
            result = self.embeddings.search("select * from txtai where text in (:x, :y)", parameters={"x": self.data[1], "y": self.data[4]})
            self.assertEqual({row["text"] for row in result}, {self.data[1], self.data[4]})

            # Test a repeated bind parameter followed by another bind parameter
            result = self.embeddings.search(
                "select * from txtai where text like :document or text like :document or text like :document or id = :id",
                parameters={"document": "%iceberg%", "id": 4},
            )
            self.assertEqual({row["text"] for row in result}, {self.data[1], self.data[4]})

        def testSQLManySimilar(self):
            """
            Test a query with more than 10 similar clauses
            """

            words = ["apple", "banana", "cherry", "date", "elder", "fig", "grape", "honey", "ice", "jack", "kiwi", "lemon"]

            embeddings = Embeddings({"keyword": True, "content": self.backend})
            embeddings.index([(uid, f"{word} pie", None) for uid, word in enumerate(words)])

            where = " or ".join(f"similar('{word}')" for word in words[:11])
            results = embeddings.search(f"select id from txtai where {where}", 20)
            self.assertEqual(sorted(int(x["id"]) for x in results), list(range(11)))

            embeddings.close()

        def testSubindex(self):
            """
            Test subindex
            """

            # Build data array
            data = [(uid, text, None) for uid, text in enumerate(self.data)]

            # Disable top-level indexing and create subindex
            embeddings = Embeddings(
                {"content": self.backend, "defaults": False, "indexes": {"index1": {"path": "sentence-transformers/nli-mpnet-base-v2"}}}
            )
            embeddings.index(data)

            # Test transform
            self.assertEqual(embeddings.transform("feel good story").shape, (768,))

            # Run search
            result = embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], data[4][1])

            # Run SQL search
            result = embeddings.search("select id, text, score from txtai where similar('feel good story', 10, 0.5)")[0]
            self.assertEqual(result["text"], data[4][1])

            # Test missing index
            with self.assertRaises(IndexNotFoundError):
                embeddings.search("select id, text, score from txtai where similar('feel good story', 'notindex')")

            # Generate temp file path
            index = os.path.join(tempfile.gettempdir(), f"embeddings.{self.category()}.subindex")

            # Test load/save
            embeddings.save(index)
            embeddings.load(index)

            # Run search
            result = embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], data[4][1])

            # Update data
            data[0] = (0, "Feel good story: baby panda born", None)
            embeddings.upsert([data[0]])

            # Search for best match
            result = embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], data[0][1])

            # Check missing text is set to id when top-level indexing is disabled
            embeddings.upsert([(embeddings.count(), {"content": "empty text"}, None)])
            result = embeddings.search(f"{embeddings.count() - 1}", 1)[0]
            self.assertEqual(result["text"], str(embeddings.count() - 1))

            # Close embeddings
            embeddings.close()

        def testSubindexEmpty(self):
            """
            Test loading an empty subindex
            """

            # Build data array
            data = [(uid, {"column1": text}, None) for uid, text in enumerate(self.data)]

            # Disable top-level indexing and create subindexes
            embeddings = Embeddings(
                {
                    "content": self.backend,
                    "defaults": False,
                    "indexes": {
                        "index1": {"path": "sentence-transformers/nli-mpnet-base-v2", "columns": {"text": "column1"}},
                        "index2": {"path": "sentence-transformers/nli-mpnet-base-v2", "columns": {"text": "column2"}},
                    },
                }
            )
            embeddings.index(data)

            # Generate temp file path
            index = os.path.join(tempfile.gettempdir(), f"embeddings.{self.category()}.subindexempty")

            # Save index
            embeddings.save(index)

            # Test exists
            self.assertTrue(embeddings.exists(index))

            # Load index
            embeddings.load(index)

            # Test search
            result = embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], data[4][1]["text"])

        def testTerms(self):
            """
            Test extracting keyword terms from query
            """

            result = self.embeddings.terms("select * from txtai where similar('keyword terms')")
            self.assertEqual(result, "keyword terms")

        def testTruncate(self):
            """
            Test dimensionality truncation
            """

            # Truncate vectors to a specified number of dimensions
            embeddings = Embeddings(
                {"path": "sentence-transformers/nli-mpnet-base-v2", "dimensionality": 750, "content": self.backend, "vectors": {"revision": "main"}}
            )
            embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

            # Search for best match
            result = self.embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], self.data[4])

        def testUpsert(self):
            """
            Test upsert
            """

            # Build data array
            data = [(uid, text, None) for uid, text in enumerate(self.data)]

            # Reset embeddings for test
            self.embeddings.ann = None
            self.embeddings.database = None

            # Create an index for the list of text
            self.embeddings.upsert(data)

            # Update data
            data[0] = (0, "Feel good story: baby panda born", None)
            self.embeddings.upsert([data[0]])

            # Search for best match
            result = self.embeddings.search("feel good story", 1)[0]
            self.assertEqual(result["text"], data[0][1])

        def testUpsertBatch(self):
            """
            Test upsert batch
            """

            try:
                # Build data array
                data = [(uid, text, None) for uid, text in enumerate(self.data)]

                # Reset embeddings for test
                self.embeddings.ann = None
                self.embeddings.database = None

                # Create an index for the list of text
                self.embeddings.upsert(data)

                # Set batch size to 1
                self.embeddings.config["batch"] = 1

                # Update data
                data[0] = (0, "Feel good story: baby panda born", None)
                data[1] = (0, "Not good news", None)
                self.embeddings.upsert([data[0], data[1]])

                # Search for best match
                result = self.embeddings.search("feel good story", 1)[0]

                self.assertEqual(result["text"], data[0][1])
            finally:
                del self.embeddings.config["batch"]

        def testUpsertDocuments(self):
            """
            Test index and upsert with documents that share the same id
            """

            embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "content": self.backend})

            # Create an index with two documents for the same id in the same batch
            data = [{"id": uid, "text": text} for uid, text in enumerate(self.data)]
            data.append({"id": 5, "text": "Make huge profits without work", "category": "spam"})
            embeddings.index(data)

            # Update data, with documents for the same id in separate batches
            embeddings.config["batch"] = 1
            data = [{"id": 0, "text": "Feel good story: baby panda born", "category": "old"}, {"id": 0, "text": "Not good news", "category": "new"}]
            embeddings.upsert(data)

            # Search for best match
            result = embeddings.search("select text, category from txtai where similar('feel good story')", 1)[0]
            self.assertEqual(result["text"], "Feel good story: baby panda born")
            self.assertEqual(result["category"], "new")

            # Each id has a single document
            self.assertEqual(embeddings.search("select category from txtai where id = '5'"), [{"category": "spam"}] * 2)

            embeddings.close()

        def category(self):
            """
            Content backend category.

            Returns:
                category
            """

            return self.__class__.__name__.lower().replace("test", "")
