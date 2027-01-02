"""
Tabular module tests
"""

import os
import tempfile
import unittest

import numpy as np

from txtai.pipeline import Tabular

# pylint: disable=C0411
from utils import Utils


class TestTabular(unittest.TestCase):
    """
    Tabular tests.
    """

    @classmethod
    def setUpClass(cls):
        """
        Create single tabular instance
        """

        cls.tabular = Tabular("id", ["text"])

    def testArrayColumns(self):
        """
        Test rows with NumPy array values, such as list columns read from a Parquet file
        """

        tabular = Tabular("id", ["text"], True)

        rows = tabular([{"id": 0, "text": "This is a test", "vector": np.array([0.1, 0.2])}])
        _, data, _ = rows[1]

        self.assertEqual(data["vector"].tolist(), [0.1, 0.2])

    def testArrayText(self):
        """
        Test array values when all columns are used for text
        """

        row = {"id": 0, "text": "Counts", "values": np.array([1, 2])}
        self.assertEqual(Tabular("id")(row), [(0, "Counts. [1 2]", None)])

    def testContent(self):
        """
        Test parsing additional content
        """

        tabular = Tabular("id", ["text"], True)

        row = {"id": 0, "text": "This is a test", "flag": 1}

        # When content is enabled, both (uid, text, tags) and (uid, data, tags) rows are generated
        # given that data doesn't necessarily include the text to index
        rows = tabular([row])
        uid, data, _ = rows[1]

        # Data should contain the entire input row
        self.assertEqual(uid, 0)
        self.assertEqual(data, row)

        # Only select flag field
        tabular.content = ["flag"]
        rows = tabular([row])
        uid, data, _ = rows[1]

        # Data should only contain a single field, flag
        self.assertEqual(uid, 0)
        self.assertTrue(list(data.keys()) == ["flag"])
        self.assertEqual(data["flag"], 1)

    def testCSV(self):
        """
        Test parsing a CSV file
        """

        rows = self.tabular([Utils.PATH + "/tabular.csv"])
        uid, text, _ = rows[0][0]

        self.assertEqual(uid, 0)
        self.assertEqual(text, "The first sentence")

    def testCSVMissingID(self):
        """
        A missing ID in a CSV file must not turn the other IDs into floats
        """

        def write(directory, rows):
            path = os.path.join(directory, "rows.csv")
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(["id,text,count"] + rows))
            return path

        tabular = Tabular("id", ["text"], True)
        with tempfile.TemporaryDirectory() as directory:
            # Integer IDs, a missing ID falls back to the row index
            rows = tabular(write(directory, [f"{2**53},a,1", f"{2**53 + 1},b,", ",c,3"]))
            self.assertEqual([row[0] for row in rows[::2]], [2**53, 2**53 + 1, 2])
            self.assertTrue(all(isinstance(row[0], int) for row in rows))
            self.assertEqual(rows[3][1], {"id": 2**53 + 1, "text": "b", "count": None})
            self.assertIsNone(rows[5][1]["id"])

            # Decimal IDs and a column without any IDs
            rows = tabular(write(directory, ["1.5,a,1", ",b,2"]))
            self.assertEqual([row[0] for row in rows[::2]], [1.5, 1])

            rows = tabular(write(directory, [",a,1", ",b,2"]))
            self.assertEqual([row[0] for row in rows[::2]], [0, 1])

    def testDict(self):
        """
        Test parsing a dict
        """

        rows = self.tabular([{"id": 0, "text": "This is a test"}])
        uid, text, _ = rows[0]

        self.assertEqual(uid, 0)
        self.assertEqual(text, "This is a test")

    def testDictSingle(self):
        """
        Test parsing a single dict that is not wrapped in a list
        """

        row = {"id": 0, "text": "This is a test", "flag": 1}

        # A single dict returns its list of rows, same as a single CSV file
        self.assertEqual(self.tabular(row), [(0, "This is a test", None)])

        # Content rows must not be dropped
        tabular = Tabular("id", ["text"], True)
        self.assertEqual(tabular(row), [(0, "This is a test", None), (0, row, None)])

    def testDtype(self):
        """
        Test dtype parameter with a CSV file
        """

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "dtype.csv")
            with open(path, "w", encoding="utf-8") as f:
                f.write("id,city,postcode,price\n1,Vitoria,01001,9.99\n2,Madrid,28013,12.5\n")

            # Default behavior, column types are inferred
            tabular = Tabular("id", ["city", "postcode"], True)
            rows = tabular(path)
            self.assertEqual(rows[0][:2], (1, "Vitoria. 1001"))
            self.assertEqual(rows[1][1], {"id": 1, "city": "Vitoria", "postcode": 1001, "price": 9.99})

            # Override the type for a single column, other columns are still inferred
            tabular = Tabular("id", ["city", "postcode"], True, dtype={"postcode": str})
            rows = tabular(path)
            self.assertEqual(rows[0][:2], (1, "Vitoria. 01001"))
            self.assertEqual(rows[1][1], {"id": 1, "city": "Vitoria", "postcode": "01001", "price": 9.99})
            self.assertEqual(rows[2][:2], (2, "Madrid. 28013"))
            self.assertEqual(rows[3][1], {"id": 2, "city": "Madrid", "postcode": "28013", "price": 12.5})

    def testFalsyIDColumn(self):
        """
        Explicit column labels are used for IDs and excluded from default text
        """

        for column in ("", 0, "id"):
            with self.subTest(column=column):
                rows = Tabular(idcolumn=column)([{column: "doc-7", "text": "hello"}])
                self.assertEqual(rows, [("doc-7", "hello", None)])

    def testFalsyValues(self):
        """
        Test that zero and False are indexed as content
        """

        tabular = Tabular("id", ["quantity", "text"])

        # A quantity of 0 is real data. Before this was fixed, the truthy check in concat
        # dropped it and the row indexed as "Widget", losing the quantity.
        rows = tabular([{"id": 1, "quantity": 0, "text": "Widget"}])
        self.assertEqual(rows[0][1], "0. Widget")

        rows = tabular([{"id": 2, "quantity": False, "text": "Widget"}])
        self.assertEqual(rows[0][1], "False. Widget")

    def testInvalid(self):
        """
        Test invalid file paths
        """

        with self.assertRaises(ValueError):
            self.tabular([Utils.PATH + "/article.pdf"])

        with self.assertRaises(ValueError):
            self.tabular(["https://invalid.path"])

    def testList(self):
        """
        Test parsing a list
        """

        rows = self.tabular([[{"id": 0, "text": "This is a test"}]])
        uid, text, _ = rows[0][0]

        self.assertEqual(uid, 0)
        self.assertEqual(text, "This is a test")

    def testMissingColumns(self):
        """
        Test rows with uneven or missing columns
        """

        tabular = Tabular("id", ["text"], True)

        rows = tabular([{"id": 0, "text": "This is a test", "metadata": "meta"}, {"id": 1, "text": "This is a test"}])

        # When content is enabled both (id, text, tag) and (id, data, tag) tuples are generated given that
        # data doesn't necessarily include the text to index
        _, data, _ = rows[3]

        self.assertIsNone(data["metadata"])

    def testMissingIDColumnFallsBack(self):
        """
        All rows omitting the configured ID column fall back to their row indexes
        """

        records = [{"text": "first"}, {"text": "second"}]

        for textcolumns in (["text"], None):
            with self.subTest(textcolumns=textcolumns):
                rows = Tabular("id", textcolumns)(records)
                self.assertEqual(rows, [(0, "first", None), (1, "second", None)])

    def testMissingIDFallsBack(self):
        """
        Rows without an ID (missing key, None or NaN) fall back to the row index
        """

        tabular = Tabular("id", ["text"])

        rows = tabular(
            [
                {"id": "a", "text": "first"},
                {"text": "second"},
                {"id": None, "text": "third"},
                {"id": float("nan"), "text": "fourth"},
                {"id": "c", "text": "fifth"},
            ]
        )
        self.assertEqual([row[0] for row in rows], ["a", 1, 2, 3, "c"])

    def testMissingIDOtherColumns(self):
        """
        Only the configured ID column needs to retain the original record values.
        """

        records = [{"key": 2**53, "count": 4}, {"key": 2**53 + 1}, {"count": 5}]
        tabular = Tabular("key", ["count"], True)
        for rows in (tabular(records), tabular([records])[0]):
            self.assertEqual([row[0] for row in rows[::2]], [2**53, 2**53 + 1, 2])
            self.assertEqual([row[1] for row in rows[::2]], ["4.0", None, "5.0"])
            self.assertEqual([row[1]["count"] for row in rows[1::2]], [4.0, None, 5.0])

    def testMissingIDPreservesIntegers(self):
        """
        A missing ID must not round neighbouring integer IDs to the same float.
        """

        records = [{"id": 2**53, "text": "a"}, {"id": 2**53 + 1, "text": "b"}, {"text": "c"}]
        tabular = Tabular("id", ["text"], True)
        for rows in (tabular(records), tabular([records])[0]):
            self.assertEqual([row[0] for row in rows[::2]], [2**53, 2**53 + 1, 2])
            self.assertEqual(rows[3][1]["id"], 2**53 + 1)
            self.assertIsNone(rows[5][1]["id"])

    def testMixedOrder(self):
        """
        Keep dictionary rows and their content in order around nested batches
        """

        first, last = {"id": 1, "text": "first"}, {"id": 2, "text": "last"}
        for content in (False, True, []):
            tabular = Tabular("id", ["text"], content)
            for middle in ([{"text": "middle"}], Utils.PATH + "/tabular.csv"):
                self.assertEqual(tabular([first, middle, last]), tabular(first) + [tabular(middle)] + tabular(last))

    def testNoColumns(self):
        """
        Test creating text without specifying columns
        """

        tabular = Tabular("id")
        rows = tabular([{"id": 0, "text": "This is a test", "summary": "Describes text in more detail"}])
        uid, text, _ = rows[0]

        self.assertEqual(uid, 0)
        self.assertEqual(text, "This is a test. Describes text in more detail")

    def testNullValues(self):
        """
        Test that null and empty values are still skipped
        """

        tabular = Tabular("id", ["quantity", "text"])

        # NaN is the null marker column() normalizes to None, and an empty string adds
        # nothing but a separator. Both stay excluded.
        rows = tabular([{"id": 1, "quantity": float("nan"), "text": "Widget"}])
        self.assertEqual(rows[0][1], "Widget")

        rows = tabular([{"id": 2, "quantity": "", "text": "Widget"}])
        self.assertEqual(rows[0][1], "Widget")

    def testNumericTypes(self):
        """
        Mixed numeric rows preserve integer IDs and content without float rounding
        """

        data = [{"id": 2**53 + 1, "count": 2, "value": 1.5}, {"id": 2**53, "count": 3, "value": 2.5}]
        for content in (False, True, ["id"]):
            with self.subTest(content=content):
                rows = Tabular("id", ["count", "value"], content)(data)
                step = 2 if content else 1
                self.assertTrue(all(isinstance(row[0], int) for row in rows))
                self.assertEqual([row[0] for row in rows[::step]], [row["id"] for row in data])
                self.assertEqual([row[1] for row in rows[::step]], ["2. 1.5", "3. 2.5"])
                if content:
                    expected = data if content is True else [{"id": row["id"]} for row in data]
                    self.assertEqual([row[1] for row in rows[1::2]], expected)

    def testSafeopen(self):
        """
        Test safeopen confines local CSV reads to the safeopen directory.
        """

        # Dedicated safeopen directory
        directory = "/tmp/txtai-safeopen"
        os.makedirs(directory, exist_ok=True)

        tabular = Tabular("id", ["text"], safeopen=directory)

        # A CSV outside the safeopen directory is blocked when safeopen is enabled
        with self.assertRaises(IOError):
            tabular([Utils.PATH + "/tabular.csv"])

        # A CSV inside the safeopen directory is allowed
        path = os.path.join(directory, "safeopen-tabular.csv")
        with open(path, "w", encoding="utf-8") as f:
            f.write("id,text\n0,The first sentence\n")

        try:
            rows = tabular([path])
            self.assertEqual(rows[0][0][1], "The first sentence")
        finally:
            os.remove(path)

        # Default (safeopen disabled) is unchanged
        rows = self.tabular([Utils.PATH + "/tabular.csv"])
        self.assertEqual(rows[0][0][1], "The first sentence")
