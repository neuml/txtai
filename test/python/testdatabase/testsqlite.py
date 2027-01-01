"""
SQLite module tests
"""

import math

from txtai.embeddings import Embeddings

from .testrdbms import Common


class TestSQLite(Common.TestRDBMS):
    """
    Embeddings with content stored in SQLite tests.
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
        cls.backend = "sqlite"

        # Create embeddings model, backed by sentence-transformers & transformers
        cls.embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "content": cls.backend})

    @classmethod
    def tearDownClass(cls):
        """
        Cleanup data.
        """

        if cls.embeddings:
            cls.embeddings.close()

    def testExpressionFunctionIndex(self):
        """
        Test indexed expressions that wrap a JSON field in a function
        """

        expressions = [{"name": "category", "expression": "lower(category)", "index": True}]

        embeddings = Embeddings(keyword=True, content=self.backend, expressions=expressions)
        try:
            embeddings.index([{"text": "alpha", "category": "First"}, {"text": "beta", "category": "Second"}])

            # Index is created on the documents table
            result = embeddings.database.connection.execute("SELECT tbl_name FROM sqlite_master WHERE type='index' AND name='expression_category'")
            self.assertEqual(result.fetchone()[0], "documents")

            result = embeddings.search("select id, category from txtai where category = 'second'")
            self.assertEqual(result, [{"id": "1", "category": "second"}])
        finally:
            embeddings.close()

    def testFunction(self):
        """
        Test custom functions
        """

        embeddings = Embeddings(
            {
                "path": "sentence-transformers/nli-mpnet-base-v2",
                "content": self.backend,
                "functions": [{"name": "textlength", "function": "testdatabase.testsqlite.length"}],
            }
        )

        # Create an index for the list of text
        embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Search for best match
        result = embeddings.search("select textlength(text) length from txtai where id = 0", 1)[0]

        self.assertEqual(int(result["length"]), 39)

    def testFunctionNames(self):
        """
        Test custom functions passed as builtins and bound methods are registered under their own names
        """

        embeddings = Embeddings(keyword=True, content=self.backend, functions=[math.factorial, Scale(10).scale])
        try:
            embeddings.index([{"text": "alpha", "value": 4}])
            result = embeddings.search("select factorial(value) factorial, scale(value) scaled from txtai")
            self.assertEqual(result, [{"factorial": 24, "scaled": 40}])
        finally:
            embeddings.close()

    def testRegexpDefault(self):
        """
        Test default regexp function
        """

        embeddings = Embeddings(keyword=True, content=self.backend)
        try:
            embeddings.index([(0, "alpha", None), (1, "beta", None)])
            result = embeddings.search("select text from txtai where text regexp '^a'")
            self.assertEqual([row["text"] for row in result], ["alpha"])
            self.assertEqual(embeddings.search("select text from txtai where NULL regexp '^a'"), [])
        finally:
            embeddings.close()

    def testRegexpFunction(self):
        """
        Test custom regexp overrides the default
        """

        embeddings = Embeddings(
            keyword=True, content=self.backend, functions=[{"name": "REGEXP", "argcount": 2, "function": "testdatabase.testsqlite.matchall"}]
        )
        try:
            embeddings.index([(0, "alpha", None), (1, "beta", None)])
            result = embeddings.search("select text from txtai where text regexp '^a' order by id")
            self.assertEqual([row["text"] for row in result], ["alpha", "beta"])
        finally:
            embeddings.close()

    def testRegexpNumeric(self):
        """
        Test default regexp function matches numeric values
        """

        embeddings = Embeddings(keyword=True, content=self.backend)
        try:
            embeddings.index([{"id": "a", "text": "alpha", "year": 2021, "price": 1.5}, {"id": "b", "text": "beta", "year": 1999, "price": 10.0}])

            # Integer and real JSON fields
            self.assertEqual(embeddings.search("select id from txtai where year regexp '^20'"), [{"id": "a"}])
            self.assertEqual(embeddings.search("select id from txtai where price regexp '^1\\.5$'"), [{"id": "a"}])

            # Integer section column
            self.assertEqual(embeddings.search("select id from txtai where indexid regexp '^1$'"), [{"id": "b"}])
        finally:
            embeddings.close()

    def testReindexExpressions(self):
        """
        Test expression indexes are kept after a reindex
        """

        expressions = [{"name": "textlength", "expression": "length(text)", "index": True}]

        embeddings = Embeddings(keyword=True, content=self.backend, expressions=expressions)
        embeddings.index(self.data)
        embeddings.reindex(keyword=True, expressions=expressions)

        # Check that the expression index still exists
        result = embeddings.database.connection.execute("SELECT name FROM sqlite_master WHERE type='index' AND name='expression_textlength'")
        self.assertIsNotNone(result.fetchone())

        embeddings.close()


def length(text):
    """
    Custom SQL function.
    """

    return len(text)


def matchall(pattern, value):
    """
    Custom regexp function.
    """

    return bool(pattern) and value is not None


class Scale:
    """
    Scales values by a factor. Used to test bound method custom functions.
    """

    def __init__(self, factor):
        self.factor = factor

    def scale(self, value):
        """
        Scales value by factor.

        Args:
            value: input value

        Returns:
            scaled value
        """

        return value * self.factor
