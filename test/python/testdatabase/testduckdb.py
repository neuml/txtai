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

    def testNumericDecimals(self):
        """
        Test comparing decimal JSON fields with numeric literals
        """

        embeddings = Embeddings(keyword=True, content=self.backend)
        embeddings.index(
            [
                {"id": "a", "text": "apple pie", "num": 1.5, "label": "1.5"},
                {"id": "b", "text": "banana bread", "num": 3, "label": "3"},
                {"id": "c", "text": "cherry tart", "num": 4.5, "label": "4.5"},
                {"id": "d", "text": "date cake", "num": 10, "label": "10"},
                {"id": "e", "text": "elderberry pie", "num": -1.5, "label": "-1.5"},
            ]
        )

        comparisons = {
            "num >= 2 and num <= 6": ["b", "c"],
            "num = 2": [],
            "num == 2": [],
            "num != 2": ["a", "b", "c", "d", "e"],
            "num <> 2": ["a", "b", "c", "d", "e"],
            "num < 2": ["a", "e"],
            "num <= 2": ["a", "e"],
            "num > 2": ["b", "c", "d"],
            "num >= 2": ["b", "c", "d"],
            "2 <= num": ["b", "c", "d"],
            "2 = num": [],
            "num between 2 and 6": ["b", "c"],
            "num in (2, 3, 10)": ["b", "d"],
            "num not in (2, 3, 10)": ["a", "c", "e"],
            "num not between 2 and 6": ["a", "d", "e"],
            "num = -2": [],
            "num between -2 and -1": ["e"],
            "num in (-2, -1)": [],
        }
        for predicate, expected in comparisons.items():
            with self.subTest(predicate=predicate):
                result = embeddings.search(f"select id from txtai where {predicate} order by id", 10)
                self.assertEqual([row["id"] for row in result], expected)

        # String equality, LIKE and IN continue to compare as strings
        for predicate, expected in [("label = '3'", ["b"]), ("label like '%4.5%'", ["c"]), ("label in ('1.5', '10')", ["a", "d"])]:
            with self.subTest(predicate=predicate):
                result = embeddings.search(f"select id from txtai where {predicate} order by id", 10)
                self.assertEqual([row["id"] for row in result], expected)

        # Comparisons are also rewritten in SELECT and HAVING clauses
        self.assertEqual(embeddings.search("select num = 2 as match from txtai where id = 'a'"), [{"match": False}])
        self.assertEqual(
            embeddings.search("select num from txtai group by num having num >= 2 and num <= 6 order by num"),
            [{"num": "3"}, {"num": "4.5"}],
        )

        # CAST/TRY_CAST type parameters and function arguments must not be rewritten
        for cast in ("cast", "try_cast"):
            with self.subTest(cast=cast):
                result = embeddings.search(f"select id from txtai where {cast}(num as decimal(10,2)) = 3 order by id")
                self.assertEqual([row["id"] for row in result], ["b"])

        self.assertEqual(
            embeddings.database.literaltypes("round(json_extract_string(data, '$.num'), 2) = 3"),
            "round(json_extract_string(data, '$.num'), 2) = 3e0",
        )
        self.assertEqual(
            embeddings.database.literaltypes("json_extract_string(data, '$.num') = 9007199254740992"),
            "json_extract_string(data, '$.num') = 9007199254740992e0",
        )
        self.assertEqual(
            embeddings.database.literaltypes("json_extract_string(data, '$.num') = 9007199254740993"),
            "json_extract_string(data, '$.num') = 9007199254740993",
        )

        # Exercise non-comparison and malformed expression paths without changing unrelated literals
        jsonfield = "json_extract_string(data, '$.num')"
        literals = {
            "label = 'json_extract_string'": "label = 'json_extract_string'",
            f"{jsonfield} = 2 and id = 1": f"{jsonfield} = 2e0 and id = 1",
            f"{jsonfield} between 2": f"{jsonfield} between 2",
            f"{jsonfield} = 2 and id between 1 and 3": f"{jsonfield} = 2e0 and id between 1 and 3",
            f"{jsonfield} in": f"{jsonfield} in",
            f"{jsonfield} in 2": f"{jsonfield} in 2",
            f"{jsonfield} in (2, 3": f"{jsonfield} in (2, 3",
            f"{jsonfield} = 2 and id in (1, 3)": f"{jsonfield} = 2e0 and id in (1, 3)",
            f"{jsonfield} = 100000000000000000": f"{jsonfield} = 100000000000000000",
        }
        for clause, expected in literals.items():
            with self.subTest(clause=clause):
                self.assertEqual(embeddings.database.literaltypes(clause), expected)

        # Bind parameters already preserve their DOUBLE type
        result = embeddings.search("select id from txtai where num >= :value order by id", 10, parameters={"value": 2.0})
        self.assertEqual([row["id"] for row in result], ["b", "c", "d"])

        # Verify comparisons still work after save/copy and reload
        index = os.path.join(tempfile.gettempdir(), f"embeddings.{self.backend}.numeric.decimals")
        embeddings.save(index)
        embeddings.close()

        embeddings = Embeddings()
        embeddings.load(index)
        self.assertEqual(embeddings.search("select id from txtai where num >= 2 and num <= 6 order by id"), [{"id": "b"}, {"id": "c"}])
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
