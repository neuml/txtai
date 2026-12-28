"""
Client module tests
"""

import os
import time
import tempfile

from txtai.embeddings import Embeddings

from .testrdbms import Common


class TestClient(Common.TestRDBMS):
    """
    Embeddings with content stored in a client RDBMS.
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
        cls.embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2"})

    @classmethod
    def tearDownClass(cls):
        """
        Cleanup data.
        """

        if cls.embeddings:
            cls.embeddings.close()

    def setUp(self):
        """
        Set unique database path for each test.
        """

        # Generate unique database path and set on embeddings
        path = os.path.join(tempfile.gettempdir(), f"{int(time.time() * 1000)}.sqlite")
        self.backend = f"sqlite:///{path}"

        self.embeddings.config["content"] = self.backend

    def testQuotedColon(self):
        """
        Test that a colon within quotes is not read as a bind parameter
        """

        embeddings = Embeddings(keyword=True, content=self.backend)
        embeddings.index([("route", "/users/:id", None), ("time", "starts at :30", None), ("quote", "it's :id", None), ("slash", "D\\:id", None)])

        # Colon in a string literal
        self.assertEqual(embeddings.search("select id from txtai where text = 'starts at :30'"), [{"id": "time"}])

        # Same name in a string literal and in a bind parameter
        result = embeddings.search("select id from txtai where text = '/users/:id' and id = :id", parameters={"id": "route"})
        self.assertEqual(result, [{"id": "route"}])

        # String literal with an escaped quote
        result = embeddings.search("select id from txtai where text = 'it''s :id' and id = :id", parameters={"id": "quote"})
        self.assertEqual(result, [{"id": "quote"}])

        # String literal with a backslash before the colon
        self.assertEqual(embeddings.search("select id from txtai where text = 'D\\:id'"), [{"id": "slash"}])

        # Colon in a column alias
        result = embeddings.search('select id "name :id" from txtai where id = :id', parameters={"id": "time"})
        self.assertEqual(result, [{"name :id": "time"}])

        # Bind parameter between bracketed names that have a quote
        result = embeddings.search("select cast(:x as [it's]) a, cast(:x as [that's]) b from txtai", 1, parameters={"x": 42})
        self.assertEqual(result, [{"a": 42, "b": 42}])

        embeddings.close()

    def testSchema(self):
        """
        Test database creation with a specified schema
        """

        # Default sequence id
        embeddings = Embeddings(path="sentence-transformers/nli-mpnet-base-v2", content=self.backend, schema="txtai")
        embeddings.index(self.data)

        result = embeddings.search("feel good story", 1)[0]
        self.assertEqual(result["text"], self.data[4])
