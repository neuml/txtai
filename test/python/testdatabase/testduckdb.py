"""
DuckDB module tests
"""

import os
import tempfile
import unittest

from txtai.database import SQLError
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
        embeddings.index(
            [
                {"id": "a", "text": "apple pie", "price": 3, "weight": 1.5, "code": "10", "size": {"value": 7}},
                {"id": "b", "text": "banana bread", "price": 10, "weight": -2.0, "code": "x", "size": {"value": 1}},
            ]
        )

        def ids(query, parameters=None):
            return sorted(x["id"] for x in embeddings.search(query, parameters=parameters))

        # Comparisons with numeric literals, between, in and bind parameters
        self.assertEqual(ids("select id from txtai where price > 5"), ["b"])
        self.assertEqual(ids("select id from txtai where 5 < price"), ["b"])
        self.assertEqual(ids("select id from txtai where price = 3"), ["a"])
        self.assertEqual(ids("select id from txtai where weight < 0"), ["b"])
        self.assertEqual(ids("select id from txtai where size.value > 5"), ["a"])
        self.assertEqual(ids("select id from txtai where price between 2 and 5"), ["a"])
        self.assertEqual(ids("select id from txtai where price in (3, 10)"), ["a", "b"])
        self.assertEqual(ids("select id from txtai where price > :price", {"price": 5}), ["b"])
        self.assertEqual(ids("select id from txtai where code = '10'"), ["a"])

        # Setting persists across save/copy
        with tempfile.TemporaryDirectory() as directory:
            embeddings.save(directory)
            self.assertEqual(ids("select id from txtai where price > 5"), ["b"])

        embeddings.close()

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
