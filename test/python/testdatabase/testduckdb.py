"""
DuckDB module tests
"""

import os
import tempfile
import unittest

import duckdb

from txtai.database import DatabaseFactory, SQLError
from txtai.embeddings import Embeddings

from .testrdbms import Common


class TestDuckDB(Common.TestRDBMS):
    """
    Embeddings with content stored in DuckDB.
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
        cls.backend = "duckdb"

        # Create embeddings model, backed by sentence-transformers & transformers
        cls.embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "content": cls.backend})

    @classmethod
    def tearDownClass(cls):
        """
        Cleanup data.
        """

        if cls.embeddings:
            cls.embeddings.close()

    def testAborted(self):
        """
        Test SQL errors that abort the transaction
        """

        embeddings = Embeddings(keyword=True, content=self.backend)
        embeddings.index([(0, "apple pie", None), (1, "banana bread", None)])

        # All errors abort the transaction
        with self.assertRaises(SQLError) as context:
            embeddings.search("select id from txtai where text = :x", parameters={"x": 1})

        self.assertIn("This error aborted the DuckDB transaction.", str(context.exception))
        self.assertIn("the transaction has been rolled back", str(context.exception))

        embeddings.close()

    def testAbortedNoTransaction(self):
        """
        Test that a SQL error without an active transaction doesn't roll back anything
        """

        embeddings = Embeddings(keyword=True, content=self.backend)
        embeddings.index([(0, "apple pie", None), (1, "banana bread", None)])

        # End the active transaction, a failed statement outside of a transaction doesn't abort anything
        embeddings.database.connection.commit()

        with self.assertRaises(SQLError):
            embeddings.search("select id from txtai where text = :x", parameters={"x": 1})

        # Committed data is intact
        self.assertEqual(embeddings.search("select id from txtai order by id"), [{"id": "0"}, {"id": "1"}])

        embeddings.close()

    def testAbortedRecover(self):
        """
        Test that an instance can be used again after a SQL error that aborts the transaction
        """

        index = os.path.join(tempfile.gettempdir(), f"embeddings.{self.backend}.recover")

        embeddings = Embeddings(keyword=True, content=self.backend)
        embeddings.index([(0, "apple pie", None), (1, "banana bread", None)])

        # Commit data, then add an unsaved document
        embeddings.save(index)
        embeddings.upsert([(2, "cherry tart", None)])

        with self.assertRaises(SQLError):
            embeddings.search("select id from txtai where text = :x", parameters={"x": 1})

        # Unsaved document is rolled back, committed data is intact
        self.assertEqual(embeddings.search("select id from txtai order by id"), [{"id": "0"}, {"id": "1"}])

        # Instance accepts new changes
        embeddings.upsert([(3, "date cake", None)])
        self.assertEqual(embeddings.search("select id from txtai order by id"), [{"id": "0"}, {"id": "1"}, {"id": "3"}])

        embeddings.close()

    def testAbortedUnsaved(self):
        """
        Test that an instance can be used again after a SQL error when the index was never saved
        """

        embeddings = Embeddings(keyword=True, content=self.backend)
        embeddings.index([(0, "apple pie", None), (1, "banana bread", None)])

        # Nothing was committed, so the rollback also removes the tables
        with self.assertRaises(SQLError):
            embeddings.search("select id from txtai where text = :x", parameters={"x": 1})

        # Tables are recreated and the instance accepts new changes
        self.assertEqual(embeddings.search("select id from txtai order by id"), [])

        embeddings.upsert([(3, "date cake", None)])
        self.assertEqual(embeddings.search("select id from txtai order by id"), [{"id": "3"}])

        embeddings.close()

    @unittest.skipIf(os.name == "nt", "testArchive skipped on Windows")
    def testArchive(self):
        """
        Test embeddings index archiving
        """

        super().testArchive()

    def testFunction(self):
        """
        Test custom functions
        """

        embeddings = Embeddings(
            {
                "path": "sentence-transformers/nli-mpnet-base-v2",
                "content": self.backend,
                "functions": [{"name": "textlength", "function": "testdatabase.testduckdb.length"}],
            }
        )

        # Create an index for the list of text
        embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Search for best match
        result = embeddings.search("select textlength(text) length from txtai where id = 0", 1)[0]

        self.assertEqual(int(result["length"]), 39)

    def testNumeric(self):
        """
        Test comparing JSON fields with numbers
        """

        embeddings = Embeddings(keyword=True, content=self.backend)
        embeddings.index([{"id": "a", "text": "apple pie", "price": 3}, {"id": "b", "text": "banana bread", "price": 10}])

        self.assertEqual(embeddings.search("select id from txtai where price > 5"), [{"id": "b"}])
        self.assertEqual(embeddings.search("select id from txtai where price between 2 and 5"), [{"id": "a"}])

        # Verify setting persists after save/copy
        index = os.path.join(tempfile.gettempdir(), f"embeddings.{self.backend}.numeric")
        embeddings.save(index)
        self.assertEqual(embeddings.search("select id from txtai where price > 5"), [{"id": "b"}])

        embeddings.close()

    def testParameters(self):
        """
        Test bind parameters alongside string literals, quoted identifiers and type casts
        """

        embeddings = Embeddings(keyword=True, content=self.backend)
        embeddings.index(
            [
                {"id": "0", "text": "hello :x world"},
                {"id": "1", "text": "it's :x here"},
            ]
        )

        # String literal containing :x must not be rewritten
        self.assertEqual(
            embeddings.search("select id from txtai where text = 'hello :x world' and id = :x", parameters={"x": "0"}),
            [{"id": "0"}],
        )

        # LIKE pattern containing :x must not be rewritten
        self.assertEqual(
            embeddings.search("select id from txtai where text like '%:x%' and id = :x", parameters={"x": "1"}),
            [{"id": "1"}],
        )

        # Quoted identifier containing :x must not be rewritten
        self.assertEqual(
            embeddings.search('select id as "id:x" from txtai where id = :x', parameters={"x": "0"}),
            [{"id:x": "0"}],
        )

        # DuckDB :: type cast matching a parameter name must not be rewritten
        self.assertEqual(
            embeddings.database.formatargs(("select id::varchar from txtai where id = :varchar", {"varchar": "0"})),
            ("select id::varchar from txtai where id = ?", ["0"]),
        )

        embeddings.close()

    def testSaveOpen(self):
        """
        Test that a saved database isn't deleted while another index has it open
        """

        with tempfile.TemporaryDirectory() as index:
            first = Embeddings(keyword=True, content=self.backend)
            first.index([(0, "apple pie", None)])
            first.save(index)
            first.close()

            first.load(index)
            second = Embeddings(keyword=True, content=self.backend)
            second.index([(1, "banana bread", None)])
            with self.assertRaises(duckdb.ConnectionException):
                second.save(index)

            # Saved documents are still there
            first.close()
            first.load(index)
            self.assertEqual(first.search("select id from txtai"), [{"id": "0"}])
            first.close()

            second.save(index)
            second.close()

            second.load(index)
            self.assertEqual(second.search("select id from txtai"), [{"id": "1"}])
            second.close()

    def testSaveOther(self):
        """
        Test that changes to a loaded index saved to another path aren't persisted to the current path
        """

        with tempfile.TemporaryDirectory() as directory:
            source, target = os.path.join(directory, "source"), os.path.join(directory, "target")

            embeddings = Embeddings(keyword=True, content=self.backend)
            embeddings.index([(0, "apple pie", None)])
            embeddings.save(source)
            embeddings.close()

            database = DatabaseFactory.create({"content": self.backend})
            database.load(os.path.join(source, "documents"))
            database.insert([(1, "banana bread", None)], 1)
            os.makedirs(target)
            database.save(os.path.join(target, "documents"))
            database.close()

            for path, count in ((source, 1), (target, 2)):
                database.load(os.path.join(path, "documents"))
                self.assertEqual(database.count(), count)
                database.close()

    def testSaveReplace(self):
        """
        Test replacing a saved database when the index that saved it is still in use
        """

        with tempfile.TemporaryDirectory() as index:
            first = Embeddings(keyword=True, content=self.backend)
            first.index([(0, "apple pie", None)])
            first.save(index)

            second = Embeddings(keyword=True, content=self.backend)
            second.index([(1, "banana bread", None)])
            second.save(index)
            second.upsert([(2, "cherry cake", None)])
            second.save(index)

            embeddings = Embeddings()
            embeddings.load(index)
            self.assertEqual(embeddings.search("select id from txtai order by id"), [{"id": "1"}, {"id": "2"}])

            # The first index keeps its own documents
            self.assertEqual(first.search("select id from txtai"), [{"id": "0"}])

            for x in (first, second, embeddings):
                x.close()

    def testSaveTransaction(self):
        """
        Test changes made after a save are only persisted by the next save
        """

        index = os.path.join(tempfile.gettempdir(), f"embeddings.{self.backend}.transaction")

        embeddings = Embeddings(keyword=True, content=self.backend)
        embeddings.index([(0, "apple pie", None)])

        # The second save commits to the current path
        embeddings.save(index)
        embeddings.save(index)

        embeddings.upsert([(1, "banana bread", None)])

        # Errors roll back to the last save
        with self.assertRaises(SQLError):
            embeddings.search("select invalid(text) from txtai")

        self.assertEqual(embeddings.database.count(), 1)
        embeddings.close()

        embeddings = Embeddings()
        embeddings.load(index)

        self.assertEqual(embeddings.search("select id from txtai"), [{"id": "0"}])
        embeddings.close()


def length(text):
    """
    Custom SQL function.
    """

    return len(text)
