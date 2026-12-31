"""
SQL module tests
"""

import unittest

from txtai.database import DatabaseFactory, SQL, SQLError
from txtai.database.sql import Aggregate


class TestSQL(unittest.TestCase):
    """
    Test SQL parsing and generation.
    """

    @classmethod
    def setUpClass(cls):
        """
        Initialize test data.
        """

        # Create SQL parser for SQLite
        cls.db = DatabaseFactory.create({"content": True})
        cls.db.initialize()

        cls.sql = SQL(cls.db)

    def testAggregateAlias(self):
        """
        Test Aggregate merges, groups and orders aliased columns
        """

        aggregate = Aggregate()

        # Aliased aggregate columns are merged
        self.assertEqual(aggregate("select count(*) as n from txtai", [{"n": 3}, {"n": 2}]), [{"n": 5}])
        self.assertEqual(aggregate("select max(price) 'Max Price' from txtai", [{"Max Price": 3}, {"Max Price": 9}]), [{"Max Price": 9}])

        # Aliased avg() is weighted by an aliased count() of the same column
        query = "select count(price) as n, avg(price) as a from txtai"
        self.assertEqual(aggregate(query, [{"n": 2, "a": 100.0}, {"n": 8, "a": 10.0}]), [{"n": 10, "a": 28.0}])

        # Aliased aggregate columns are merged per group and ordered by alias
        query = "select color, count(*) as total from txtai group by color order by total desc"
        results = [{"color": "red", "total": 2}, {"color": "green", "total": 1}, {"color": "red", "total": 2}]
        self.assertEqual(aggregate(query, results), [{"color": "red", "total": 4}, {"color": "green", "total": 1}])

        # Group by the expression of an aliased column
        query = "select text t, count(*) from txtai group by text"
        results = [{"t": "x", "count(*)": 1}, {"t": "y", "count(*)": 2}, {"t": "x", "count(*)": 3}]
        self.assertEqual(aggregate(query, results), [{"t": "x", "count(*)": 4}, {"t": "y", "count(*)": 2}])

        # Order by an alias or by the expression of an aliased column
        results = [{"id": 1, "s": 0.2}, {"id": 2, "s": 0.9}, {"id": 3, "s": 0.5}]
        expected = [{"id": 2, "s": 0.9}, {"id": 3, "s": 0.5}, {"id": 1, "s": 0.2}]
        self.assertEqual(aggregate("select id, score as s from txtai order by s desc", results), expected)
        self.assertEqual(aggregate("select id, score as s from txtai order by score desc", results), expected)

    def testAggregateAvg(self):
        """
        Test Aggregate combines avg() results as a count()-weighted mean, not an unweighted
        average of averages
        """

        aggregate = Aggregate()

        # 2 rows averaging 100 and 8 rows averaging 10 must combine to the true weighted mean, 28
        query = "select count(price), avg(price) from txtai"
        results = [{"count(price)": 2, "avg(price)": 100.0}, {"count(price)": 8, "avg(price)": 10.0}]
        self.assertEqual(aggregate(query, results), [{"count(price)": 10, "avg(price)": 28.0}])

        # A single shard's average passes through unchanged
        self.assertEqual(aggregate("select avg(price) from txtai", [{"avg(price)": 42.0}]), [{"avg(price)": 42.0}])

        # Combining averages from multiple shards with no count() to weight by cannot be done
        # correctly, so it must raise rather than return an unweighted, silently wrong result
        with self.assertRaises(SQLError):
            aggregate("select avg(price) from txtai", [{"avg(price)": 100.0}, {"avg(price)": 10.0}])

    def testAggregateAvgNull(self):
        """
        Test Aggregate weights avg() by the non-NULL count of the averaged column
        """

        aggregate = Aggregate()

        # Shard A has prices [100, NULL], shard B has eight prices of 10, the true average is 180 / 9 = 20
        query = "select count(*), count(price), avg(price) from txtai"
        results = [{"count(*)": 2, "count(price)": 1, "avg(price)": 100.0}, {"count(*)": 8, "count(price)": 8, "avg(price)": 10.0}]
        self.assertEqual(aggregate(query, results), [{"count(*)": 10, "count(price)": 9, "avg(price)": 20.0}])

        # Shard A has x priced [100, NULL, NULL], shard B has x priced [10, 10, 10], the true average is 130 / 4 = 32.5
        query = "select text, count(*), count(price), avg(price) from txtai group by text"
        results = [
            {"text": "x", "count(*)": 3, "count(price)": 1, "avg(price)": 100.0},
            {"text": "x", "count(*)": 3, "count(price)": 3, "avg(price)": 10.0},
        ]
        self.assertEqual(aggregate(query, results), [{"text": "x", "count(*)": 6, "count(price)": 4, "avg(price)": 32.5}])

        # count(*) alone cannot weight avg() correctly when the averaged column has NULLs
        with self.assertRaises(SQLError):
            aggregate("select count(*), avg(price) from txtai", [{"count(*)": 2, "avg(price)": 100.0}, {"count(*)": 8, "avg(price)": 10.0}])

    def testAggregateCase(self):
        """
        Test Aggregate combines aggregate columns written in any case
        """

        aggregate = Aggregate()

        query = "select COUNT(*), Sum(price), MAX(price) from txtai"
        results = [{"COUNT(*)": 1, "Sum(price)": 1.0, "MAX(price)": 1.0}, {"COUNT(*)": 2, "Sum(price)": 5.0, "MAX(price)": 4.0}]
        self.assertEqual(aggregate(query, results), [{"COUNT(*)": 3, "Sum(price)": 6.0, "MAX(price)": 4.0}])

        # The count() column weighting an avg() is matched without regard to the
        # case of the column name inside the parentheses, in either direction
        query = "select count(Price), avg(price) from txtai"
        results = [{"count(Price)": 2, "avg(price)": 100.0}, {"count(Price)": 8, "avg(price)": 10.0}]
        self.assertEqual(aggregate(query, results), [{"count(Price)": 10, "avg(price)": 28.0}])

        query = "select COUNT(price) as n, AVG(Price) as a from txtai"
        results = [{"n": 2, "a": 100.0}, {"n": 8, "a": 10.0}]
        self.assertEqual(aggregate(query, results), [{"n": 10, "a": 28.0}])

    def testAggregateGroupConcat(self):
        """
        Test Aggregate combines partial GROUP_CONCAT results
        """

        aggregate = Aggregate()

        query = "select group_concat(text) as all_text from txtai"
        results = [{"all_text": "virus one"}, {"all_text": "virus two"}]
        self.assertEqual(aggregate(query, results), [{"all_text": "virus one,virus two"}])

        # Custom literal separators are retained when partial results are joined
        query = "select group_concat(text, '|') as all_text from txtai"
        self.assertEqual(aggregate(query, results), [{"all_text": "virus one|virus two"}])

        # NULL partial results are ignored, as they are for other aggregates
        results = [{"all_text": None}, {"all_text": "virus one"}]
        self.assertEqual(aggregate("select group_concat(text) as all_text from txtai", results), [{"all_text": "virus one"}])

        # Groups merge independently
        query = "select category, group_concat(text) as all_text from txtai group by category"
        results = [
            {"category": "a", "all_text": "virus one"},
            {"category": "a", "all_text": "virus two"},
            {"category": "b", "all_text": "other one"},
            {"category": "b", "all_text": "other two"},
        ]
        self.assertEqual(
            aggregate(query, results),
            [{"category": "a", "all_text": "virus one,virus two"}, {"category": "b", "all_text": "other one,other two"}],
        )

        # Window functions return one row per input row and are not collapsed
        query = "select id, group_concat(text) over () as all_text from txtai"
        results = [{"id": "0", "all_text": "virus one,virus two"}, {"id": "1", "all_text": "virus one,virus two"}]
        self.assertEqual(aggregate(query, results), results)

    def testAggregateGroupConcatSeparatorValidation(self):
        """
        Test GROUP_CONCAT rejects non-literal separator expressions when merging partials
        """

        aggregate = Aggregate()
        results = [{"all_text": "virus one"}, {"all_text": "virus two"}]

        for query in [
            "select group_concat(text, sep) as all_text from txtai",
            "select group_concat(text, '|' || '-') as all_text from txtai",
        ]:
            with self.subTest(query=query):
                with self.assertRaises(SQLError):
                    aggregate(query, results)

    def testAggregateGroupConcatSpacedName(self):
        """
        Test GROUP_CONCAT merges partials when the function name has space before its parenthesis
        """

        aggregate = Aggregate()
        query = "select group_concat (text) from txtai"
        results = [{"group_concat (text)": "virus one"}, {"group_concat (text)": "virus two"}]

        self.assertEqual(aggregate(query, results), [{"group_concat (text)": "virus one,virus two"}])

    def testAggregateGroupConcatDistinctPartialMerge(self):
        """
        Test DISTINCT GROUP_CONCAT is rejected only when combining multiple partial values
        """

        aggregate = Aggregate()
        query = "select group_concat(distinct text) as all_text from txtai"
        results = [{"all_text": "virus one"}, {"all_text": "virus two"}]

        with self.assertRaisesRegex(SQLError, "not supported when combining partial results"):
            aggregate(query, results)

        self.assertEqual(aggregate(query, results[:1]), results[:1])

    def testAggregateGroupConcatOrderedPartialMerge(self):
        """
        Test inner ORDER BY is rejected when combining GROUP_CONCAT partial values
        """

        aggregate = Aggregate()

        def merge(expression, values):
            combiner = aggregate.aggcolumns(["all_text"], {"all_text": expression})["all_text"]
            return combiner(values)

        for expression in ["group_concat(text order by text)", "group_concat(text, '|' order by text)"]:
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(SQLError, "not supported when combining partial results"):
                    merge(expression, ["virus one", "virus two"])

        # A single partial value needs no merge and passes through unchanged.
        self.assertEqual(merge("group_concat(text order by text)", ["virus one"]), "virus one")

    def testAggregateDefaultSortNull(self):
        """
        Test default score ordering keeps NULLs last and preserves equal-score order
        """

        aggregate = Aggregate()
        query = "select id, score from txtai"

        with self.subTest(scores="all NULL"):
            results = [{"id": "a", "score": None}, {"id": "b", "score": None}]
            self.assertEqual(aggregate(query, results), results)

        with self.subTest(scores="mixed"):
            results = [
                {"id": "a", "score": None},
                {"id": "b", "score": 0.0},
                {"id": "c", "score": -0.25},
                {"id": "d", "score": 0.5},
                {"id": "e", "score": None},
                {"id": "f", "score": 0.5},
            ]
            self.assertEqual([row["id"] for row in aggregate(query, results)], ["d", "f", "b", "c", "a", "e"])

        with self.subTest(scores="mixed SQL types"):
            results = [{"id": "number", "score": 1}, {"id": "text", "score": "2"}, {"id": "null", "score": None}]
            self.assertEqual([row["id"] for row in aggregate("select id, price as score from txtai", results)], ["text", "number", "null"])

    def testAggregateDistinct(self):
        """
        Test Aggregate merges group by and distinct rows returned by multiple shards
        """

        aggregate = Aggregate()

        # Each shard returns the same groups
        results = [{"tag": "a"}, {"tag": "b"}, {"tag": "a"}, {"tag": "b"}]
        self.assertEqual(aggregate("select tag from txtai group by tag", results), [{"tag": "a"}, {"tag": "b"}])
        self.assertEqual(aggregate("select tag from txtai group by 1 order by tag desc", results), [{"tag": "b"}, {"tag": "a"}])

        # Each shard returns the same distinct rows
        self.assertEqual(aggregate("select distinct tag from txtai", results), [{"tag": "a"}, {"tag": "b"}])
        self.assertEqual(aggregate("SELECT DISTINCT tag FROM txtai ORDER BY tag DESC", results), [{"tag": "b"}, {"tag": "a"}])

        # Rows aren't merged when the group by column isn't selected
        results = [{"text": "x"}, {"text": "x"}]
        self.assertEqual(aggregate("select text from txtai group by tag", results), results)
        self.assertEqual(aggregate("select text from txtai group by text, tag", results), results)

    def testAggregateEmptyResults(self):
        """
        Test Aggregate returns empty results for a SQL query with no results
        """

        aggregate = Aggregate()

        # SQL query, no results across shards - must not raise IndexError
        self.assertEqual(aggregate("select id, text, score from txtai where similar('x')", []), [])

        # Non-SQL query with no results stays consistent
        self.assertEqual(aggregate("plain text query", []), [])

        # SQL query with results still aggregates as before
        self.assertEqual(aggregate("select count(*) from txtai", [{"count(*)": 1}, {"count(*)": 2}]), [{"count(*)": 3}])

    def testAggregateGroupby(self):
        """
        Test Aggregate groups results using mixed case and NULL group by columns
        """

        aggregate = Aggregate()

        query = "select Category, count(*) from txtai group by Category"
        results = [{"Category": "A", "count(*)": 2}, {"Category": "A", "count(*)": 1}, {"Category": "B", "count(*)": 4}]
        self.assertEqual(aggregate(query, results), [{"Category": "A", "count(*)": 3}, {"Category": "B", "count(*)": 4}])

        query = "select category, count(*) from txtai group by category"
        results = [{"category": None, "count(*)": 2}, {"category": "A", "count(*)": 1}, {"category": None, "count(*)": 3}]
        self.assertEqual(aggregate(query, results), [{"category": None, "count(*)": 5}, {"category": "A", "count(*)": 1}])

        results = [
            {"category": "B", "count(*)": 1},
            {"category": None, "count(*)": 2},
            {"category": "A", "count(*)": 3},
            {"category": "B", "count(*)": 4},
        ]
        self.assertEqual(
            aggregate(query, results), [{"category": None, "count(*)": 2}, {"category": "A", "count(*)": 3}, {"category": "B", "count(*)": 5}]
        )

        query = "select a, B, count(*) from txtai group by A, b"
        results = [{"a": 1, "B": None, "count(*)": 1}, {"a": 1, "B": "x", "count(*)": 2}, {"a": 1, "B": None, "count(*)": 3}]
        self.assertEqual(aggregate(query, results), [{"a": 1, "B": None, "count(*)": 4}, {"a": 1, "B": "x", "count(*)": 2}])

    def testAggregateGroupbyTypes(self):
        """
        Test mixed SQL types group separately while integer and real values can share a group
        """

        results = [
            {"price": "2", "count(*)": 1},
            {"price": 2, "count(*)": 2},
            {"price": None, "count(*)": 1},
            {"price": 2.0, "count(*)": 3},
            {"price": "10", "count(*)": 1},
        ]
        self.assertEqual(
            Aggregate()("select price, count(*) from txtai group by price", results),
            [{"price": None, "count(*)": 1}, {"price": 2, "count(*)": 5}, {"price": "10", "count(*)": 1}, {"price": "2", "count(*)": 1}],
        )

    def testAggregateMinMaxTypes(self):
        """
        Test mixed SQL types in partial MIN and MAX results with an empty shard
        """

        results = [{"min(price)": 1, "max(price)": 1}, {"min(price)": "2", "max(price)": "2"}, {"min(price)": None, "max(price)": None}]
        self.assertEqual(Aggregate()("select min(price), max(price) from txtai", results), [{"min(price)": 1, "max(price)": "2"}])

    def testAggregateNull(self):
        """
        Test Aggregate skips NULL values returned by shards with no matching rows
        """

        aggregate = Aggregate()

        query = "select count(*), max(price), avg(price) from txtai where price > 50"
        empty, result = {"count(*)": 0, "max(price)": None, "avg(price)": None}, {"count(*)": 2, "max(price)": 100.0, "avg(price)": 80.0}

        self.assertEqual(aggregate(query, [empty, result]), [result])
        self.assertEqual(aggregate(query, [empty, empty]), [empty])

    def testAggregateOrderByCase(self):
        """
        Test Aggregate matches order by columns case-insensitively
        """

        aggregate = Aggregate()

        query = "select id, score from txtai order by score desc"
        results = [{"id": 1, "score": 0.2}, {"id": 2, "score": 0.9}, {"id": 3, "score": 0.5}]
        expected = [{"id": 2, "score": 0.9}, {"id": 3, "score": 0.5}, {"id": 1, "score": 0.2}]

        # Lowercase order by sorts correctly
        self.assertEqual(aggregate(query, results), expected)

        # Uppercase and mixed-case order by columns sort identically
        self.assertEqual(aggregate("select id, score from txtai order by SCORE desc", results), expected)
        self.assertEqual(aggregate("select id, score from txtai order by Score asc", results), list(reversed(expected)))

    def testAggregateOrderByExpression(self):
        """
        Test Aggregate orders by a select expression that contains spaces
        """

        aggregate = Aggregate()

        results = [{"id": "a", "score * 2": 2}, {"id": "b", "score * 2": 6}, {"id": "c", "score * 2": 4}]
        self.assertEqual([x["id"] for x in aggregate("select id, score * 2 from txtai order by score * 2 desc", results)], ["b", "c", "a"])
        self.assertEqual([x["id"] for x in aggregate("select id, score * 2 from txtai order by score * 2 asc", results)], ["a", "c", "b"])

    def testAggregateOrderByNull(self):
        """
        Test Aggregate orders NULL values the same way as SQLite
        """

        aggregate = Aggregate()

        results = [{"id": "a", "price": 3.0}, {"id": "b", "price": None}, {"id": "c", "price": 1.0}]
        self.assertEqual([x["id"] for x in aggregate("select id, price from txtai order by price", results)], ["b", "c", "a"])
        self.assertEqual([x["id"] for x in aggregate("select id, price from txtai order by price desc", results)], ["a", "c", "b"])

    def testAggregateOrderByNulls(self):
        """
        Test Aggregate orders with nulls first/last modifiers
        """

        results = [{"id": "a", "price": 3.0}, {"id": "b", "price": None}, {"id": "c", "price": 1.0}, {"id": "d", "price": 3.0}]
        for clause, expected in [
            ("price nulls first", ["b", "c", "a", "d"]),
            ("price nulls last", ["c", "a", "d", "b"]),
            ("price asc nulls last", ["c", "a", "d", "b"]),
            ("price desc nulls first", ["b", "a", "d", "c"]),
            ("price DESC NULLS LAST", ["a", "d", "c", "b"]),
            ("price nulls last, id desc", ["c", "d", "a", "b"]),
        ]:
            with self.subTest(clause=clause):
                self.assertEqual([row["id"] for row in Aggregate()(f"select id, price from txtai order by {clause}", results)], expected)

    def testAggregateOrderByTypes(self):
        """
        Test mixed SQL types order by storage class while numeric ties stay stable
        """

        results = [
            {"id": "blob-two", "price": b"2"},
            {"id": "text-two", "price": "2"},
            {"id": "real", "price": 2.0},
            {"id": "null", "price": None},
            {"id": "one", "price": 1},
            {"id": "text-ten", "price": "10"},
            {"id": "blob-ten", "price": b"10"},
            {"id": "integer", "price": 2},
        ]
        for direction, expected in [
            ("asc", ["null", "one", "real", "integer", "text-ten", "text-two", "blob-ten", "blob-two"]),
            ("desc", ["blob-two", "blob-ten", "text-two", "text-ten", "real", "integer", "one", "null"]),
        ]:
            with self.subTest(direction=direction):
                self.assertEqual([row["id"] for row in Aggregate()(f"select id, price from txtai order by price {direction}", results)], expected)

    def testAggregatePosition(self):
        """
        Test Aggregate groups and orders by column position
        """

        aggregate = Aggregate()

        # Group by and order by column position
        query = "select text, count(*) from txtai group by 1 order by 2 desc"
        results = [
            {"text": "a", "count(*)": 2},
            {"text": "b", "count(*)": 1},
            {"text": "c", "count(*)": 1},
            {"text": "a", "count(*)": 1},
            {"text": "b", "count(*)": 3},
        ]
        self.assertEqual(aggregate(query, results), [{"text": "b", "count(*)": 4}, {"text": "a", "count(*)": 3}, {"text": "c", "count(*)": 1}])

        # Positions refer to the select clause, including aliased columns
        query = "select text t, count(*) n from txtai group by 1 order by 2 asc, 1 desc"
        results = [{"t": "x", "n": 2}, {"t": "y", "n": 1}, {"t": "z", "n": 3}, {"t": "y", "n": 1}]
        self.assertEqual(aggregate(query, results), [{"t": "y", "n": 2}, {"t": "x", "n": 2}, {"t": "z", "n": 3}])

        # Order by column position without aggregates
        results = [{"id": "a", "price": 3.0}, {"id": "b", "price": 1.0}, {"id": "c", "price": 2.0}]
        self.assertEqual([x["id"] for x in aggregate("select id, price from txtai order by 2", results)], ["b", "c", "a"])
        self.assertEqual([x["id"] for x in aggregate("select id, price from txtai order by 1 desc", results)], ["c", "b", "a"])

    def testAlias(self):
        """
        Test alias clauses
        """

        self.assertSql("select", "select a as a1 from txtai", "json_extract(data, '$.a') as a1")
        self.assertSql("select", "select a 'a1' from txtai", "json_extract(data, '$.a') 'a1'")
        self.assertSql("select", 'select a "a1" from txtai', "json_extract(data, '$.a') \"a1\"")
        self.assertSql("select", "select a a1 from txtai", "json_extract(data, '$.a') a1")
        self.assertSql(
            "select",
            "select a, b as b1, c, d + 1 as 'd1' from txtai",
            "json_extract(data, '$.a') as \"a\", json_extract(data, '$.b') as b1, "
            + "json_extract(data, '$.c') as \"c\", json_extract(data, '$.d') + 1 as 'd1'",
        )
        self.assertSql("select", "select id as myid from txtai", "s.id as myid")
        self.assertSql("select", "select length(a) t from txtai", "length(json_extract(data, '$.a')) t")
        self.assertSql("select", "select a is null as flag from txtai", "json_extract(data, '$.a') is null as flag")
        self.assertSql("select", "select a is not null flag from txtai", "json_extract(data, '$.a') is not null flag")
        self.assertSql("select", "select sum(a is null) missing from txtai", "sum(json_extract(data, '$.a') is null) missing")
        self.assertSql("select", "select iif(a is null, 1, 0) x from txtai", "iif(json_extract(data, '$.a') is null, 1, 0) x")
        self.assertSql("select", "select a + null x from txtai", "json_extract(data, '$.a') + null x")
        self.assertSql("select", "select null x from txtai", "null x")

        # Double quotes in generated aliases are escaped
        self.assertSql("select", 'select coalesce(a, "none") from txtai', 'coalesce(json_extract(data, \'$.a\'), "none") as "coalesce(a, ""none"")"')
        self.assertSql("select", 'select [say "hi"] from txtai', 'json_extract(data, \'$.say "hi"\') as "say ""hi"""')

        # A quoted literal after an operator is part of the expression, not an alias
        self.assertSql(
            "select",
            "select lower(a) || ' ' || lower(b) as c from txtai",
            "lower(json_extract(data, '$.a')) || ' ' || lower(json_extract(data, '$.b')) as c",
        )
        self.assertSql("select", "select upper(a) || '-' || b c from txtai", "upper(json_extract(data, '$.a')) || '-' || json_extract(data, '$.b') c")
        self.assertSql("select", "select upper(a) || '!' from txtai", "upper(json_extract(data, '$.a')) || '!' as \"upper(a) || '!'\"")

        self.assertSql("where", "select id as myid from txtai where myid != 3 and a != 1", "myid != 3 and json_extract(data, '$.a') != 1")
        self.assertSql("where", "select txt T from txtai where t LIKE '%abc%'", "t LIKE '%abc%'")
        self.assertSql("where", "select txt 'T' from txtai where t LIKE '%abc%'", "t LIKE '%abc%'")
        self.assertSql("where", "select txt \"T\" from txtai where t LIKE '%abc%'", "t LIKE '%abc%'")
        self.assertSql("where", "select txt as T from txtai where t LIKE '%abc%'", "t LIKE '%abc%'")
        self.assertSql("where", "select txt as 'T' from txtai where t LIKE '%abc%'", "t LIKE '%abc%'")
        self.assertSql("where", "select txt as \"T\" from txtai where t LIKE '%abc%'", "t LIKE '%abc%'")

        self.assertSql("groupby", "select id as myid, count(*) from txtai group by myid, a", "myid, json_extract(data, '$.a')")
        self.assertSql("orderby", "select id as myid from txtai order by myid, a", "myid, json_extract(data, '$.a')")

    def testBadSQL(self):
        """
        Test invalid SQL
        """

        with self.assertRaises(SQLError):
            self.db.search("select * from txtai where order by")

        with self.assertRaises(SQLError):
            self.db.search("select * from txtai where groupby order by")

        with self.assertRaises(SQLError):
            self.db.search("select * from txtai where a(1)")

        with self.assertRaises(SQLError):
            self.db.search("select a b c from txtai where id match id")

    def testBracket(self):
        """
        Test bracket expressions
        """

        self.assertSql("select", "select [a] from txtai", "json_extract(data, '$.a') as \"a\"")
        self.assertSql("select", "select [a] ab from txtai", "json_extract(data, '$.a') ab")
        self.assertSql("select", "select [abc] from txtai", "json_extract(data, '$.abc') as \"abc\"")
        self.assertSql("select", "select [id], text, score from txtai", "s.id, text, score")
        self.assertSql("select", "select [ab cd], text, score from txtai", "json_extract(data, '$.ab cd') as \"ab cd\", text, score")
        self.assertSql("select", "select [a[0]] from txtai", "json_extract(data, '$.a[0]') as \"a[0]\"")
        self.assertSql("select", "select [a[0].ab] from txtai", "json_extract(data, '$.a[0].ab') as \"a[0].ab\"")
        self.assertSql("select", "select [a[0].c[0]] from txtai", "json_extract(data, '$.a[0].c[0]') as \"a[0].c[0]\"")
        self.assertSql("select", "select avg([a]) from txtai", "avg(json_extract(data, '$.a')) as \"avg([a])\"")

        # Test single quote escaping in bracket expressions
        self.assertSql("select", "select [field'] from txtai", "json_extract(data, '$.field''') as \"field'\"")

        self.assertSql("where", "select * from txtai where [a b] < 1 or a > 1", "json_extract(data, '$.a b') < 1 or json_extract(data, '$.a') > 1")
        self.assertSql("where", "select [a[0].c[0]] a from txtai where a < 1", "a < 1")
        self.assertSql("where", "select * from txtai where [true] = 1", "json_extract(data, '$.true') = 1")
        self.assertSql("where", "select * from txtai where a = [b c]", "json_extract(data, '$.a') = json_extract(data, '$.b c')")
        self.assertSql("where", "select * from txtai where a = [a]", "json_extract(data, '$.a') = json_extract(data, '$.a')")
        self.assertSql("where", "select * from txtai where [a b] != [c d]", "json_extract(data, '$.a b') != json_extract(data, '$.c d')")
        self.assertSql("where", "select * from txtai where a not like [b c]", "json_extract(data, '$.a') not like json_extract(data, '$.b c')")
        self.assertSql("where", "select * from txtai where f(a + [b c]) > 1", "f(json_extract(data, '$.a') + json_extract(data, '$.b c')) > 1")
        self.assertSql("select", "select a + [b c] ab from txtai", "json_extract(data, '$.a') + json_extract(data, '$.b c') ab")
        self.assertSql("groupby", "select * from txtai group by [a]", "json_extract(data, '$.a')")
        self.assertSql("orderby", "select * from txtai where order by [a]", "json_extract(data, '$.a')")

    def testCase(self):
        """
        Test case expressions
        """

        self.assertSql(
            "select",
            "select id, case when flag = 1 then 'odd' else 'even' end as kind from txtai",
            "s.id, case when json_extract(data, '$.flag') = 1 then 'odd' else 'even' end as kind",
        )
        self.assertSql(
            "select",
            "select case when a = 1 then b else c end from txtai",
            "case when json_extract(data, '$.a') = 1 then json_extract(data, '$.b') else json_extract(data, '$.c') end "
            + 'as "case when a = 1 then b else c end"',
        )
        self.assertSql("select", "select case a when 1 then 'x' end k from txtai", "case json_extract(data, '$.a') when 1 then 'x' end k")
        self.assertSql(
            "select",
            "select case when a = 1 then case when b = 2 then 'x' else c end else 'z' end k from txtai",
            "case when json_extract(data, '$.a') = 1 then case when json_extract(data, '$.b') = 2 then 'x' else json_extract(data, '$.c') end "
            + "else 'z' end k",
        )
        self.assertSql(
            "select",
            "select case when a = 1 and b = 2 then 1 end k from txtai",
            "case when json_extract(data, '$.a') = 1 and json_extract(data, '$.b') = 2 then 1 end k",
        )
        self.assertSql(
            "select",
            "select case when a = 1 or b in (1, 2) then 1 end k from txtai",
            "case when json_extract(data, '$.a') = 1 or json_extract(data, '$.b') in (1, 2) then 1 end k",
        )
        self.assertSql("select", "select [end] from txtai", "json_extract(data, '$.end') as \"end\"")
        self.assertSql(
            "where",
            "select * from txtai where CASE WHEN a > 1 THEN b ELSE 0 END = 1",
            "CASE WHEN json_extract(data, '$.a') > 1 THEN json_extract(data, '$.b') ELSE 0 END = 1",
        )
        self.assertSql(
            "orderby",
            "select * from txtai order by case when a = 1 then 0 else 1 end desc, id",
            "case when json_extract(data, '$.a') = 1 then 0 else 1 end desc, s.id",
        )

    def testCast(self):
        """
        Test cast expressions don't resolve the type name as a column
        """

        self.assertSql("select", "select cast(a as integer) from txtai", "cast(json_extract(data, '$.a') as integer) as \"cast(a as integer)\"")
        self.assertSql("select", "select CAST(id AS TEXT) a from txtai", "CAST(s.id AS TEXT) a")
        self.assertSql("select", "select try_cast(a as integer) b from txtai", "try_cast(json_extract(data, '$.a') as integer) b")
        self.assertSql("where", "select * from txtai where cast(a as decimal(10, 2)) > 5", "cast(json_extract(data, '$.a') as decimal(10, 2)) > 5")
        self.assertSql(
            "where",
            "select * from txtai where cast(a as double precision) > b",
            "cast(json_extract(data, '$.a') as double precision) > json_extract(data, '$.b')",
        )
        self.assertSql(
            "orderby",
            "select * from txtai order by func(cast(a as integer), b)",
            "func(cast(json_extract(data, '$.a') as integer), json_extract(data, '$.b'))",
        )
        self.assertSql("where", "select * from txtai where cast((a) as text) = '1'", "cast((json_extract(data, '$.a')) as text) = '1'")
        self.assertSql(
            "where",
            "select * from txtai where cast(a * (b + c) as text) = '1'",
            "cast(json_extract(data, '$.a') * (json_extract(data, '$.b') + json_extract(data, '$.c')) as text) = '1'",
        )

    def testDistinct(self):
        """
        Test distinct expressions
        """

        # Attributes
        self.assertSql("select", "select distinct id from txtai", "distinct s.id")
        self.assertSql("select", "select distinct id as myid from txtai", "distinct s.id as myid")
        self.assertSql("select", "select distinct a from txtai", "distinct json_extract(data, '$.a') as \"a\"")
        self.assertSql("select", "select distinct a.b from txtai", "distinct json_extract(data, '$.a.b') as \"a.b\"")

        # Bracket expression
        self.assertSql("select", "select distinct [ab cd] from txtai", "distinct json_extract(data, '$.ab cd') as \"distinct[ab cd]\"")

        # Function expression
        self.assertSql("select", "select distinct(id) from txtai", 'distinct(s.id) as "distinct(id)"')
        self.assertSql("select", "select count(distinct id) from txtai", 'count(distinct s.id) as "count(distinct id)"')
        self.assertSql("select", "select count(distinct a) from txtai", "count(distinct json_extract(data, '$.a')) as \"count(distinct a)\"")
        self.assertSql("select", "select count(distinct avg(id)) from txtai", 'count(distinct avg(s.id)) as "count(distinct avg(id))"')
        self.assertSql(
            "select", "select count(distinct avg(a)) from txtai", "count(distinct avg(json_extract(data, '$.a'))) as \"count(distinct avg(a))\""
        )

        # Compound expression
        self.assertSql("select", "select distinct a/1 from txtai", "distinct json_extract(data, '$.a') / 1 as \"a / 1\"")
        self.assertSql("select", "select distinct(a/1) from txtai", "distinct(json_extract(data, '$.a') / 1) as \"distinct(a / 1)\"")

    def testEscapedQuote(self):
        """
        Test escaped quotes in string literals
        """

        prefix = "select * from txtai "

        # An escaped quote is part of a single string literal, not two adjacent literals
        self.assertSql("where", prefix + "where a = 'it''s'", "json_extract(data, '$.a') = 'it''s'")
        self.assertSql("where", prefix + "where a LIKE '%it''s%'", "json_extract(data, '$.a') LIKE '%it''s%'")
        self.assertSql("where", prefix + "where a = 'a''''b' and b = 1", "json_extract(data, '$.a') = 'a''''b' and json_extract(data, '$.b') = 1")
        self.assertSql("select", "select 'it''s' as a from txtai", "'it''s' as a")

    def testEscapedQuotePlaceholder(self):
        """
        Test a placeholder written into a query is read as an escaped quote
        """

        prefix = "select * from txtai "

        # The placeholder is unique per call, so a copy written into the query is left alone
        self.assertSql("where", prefix + "where a = 'x__ESCAPEDQUOTE__y'", "json_extract(data, '$.a') = 'x__ESCAPEDQUOTE__y'")

    def testGroupby(self):
        """
        Test group by clauses
        """

        prefix = "select count(*), flag from txtai "

        self.assertSql("groupby", prefix + "group by text", "text")
        self.assertSql("groupby", prefix + "group by distinct(a)", "distinct(json_extract(data, '$.a'))")
        self.assertSql("groupby", prefix + "where a > 1 group by text", "text")

    def testHaving(self):
        """
        Test having clauses
        """

        prefix = "select count(*), flag from txtai "

        self.assertSql("having", prefix + "group by text having count(*) > 1", "count(*) > 1")
        self.assertSql("having", prefix + "where flag = 1 group by text having count(*) > 1", "count(*) > 1")

    def testIsSQL(self):
        """
        Test SQL detection method
        """

        self.assertTrue(self.sql.issql("select text from txtai where id = 1"))
        self.assertFalse(self.sql.issql(1234))

    def testLimit(self):
        """
        Test limit clauses
        """

        prefix = "select count(*) from txtai "

        self.assertSql("limit", prefix + "limit 100", "100")

    def testMultipleStatements(self):
        """
        Test only the first statement is run
        """

        with self.assertRaises(SQLError):
            self.db.search("select * from txtai ; delete from sections")

        self.assertSql("select", ";select id from txtai", "s.id")
        self.assertSql("select", "select id from txtai;", "s.id")

    def testOffset(self):
        """
        Test offset clauses
        """

        prefix = "select count(*) from txtai "

        self.assertSql("offset", prefix + "limit 100 offset 50", "50")
        self.assertSql("offset", prefix + "offset 50", "50")

    def testOrderby(self):
        """
        Test order by clauses
        """

        prefix = "select * from txtai "

        self.assertSql("orderby", prefix + "order by id", "s.id")
        self.assertSql("orderby", prefix + "order by id, text", "s.id, text")
        self.assertSql("orderby", prefix + "order by id asc", "s.id asc")
        self.assertSql("orderby", prefix + "order by id desc", "s.id desc")
        self.assertSql("orderby", prefix + "order by id asc, text desc", "s.id asc, text desc")

    def testOrderbyNulls(self):
        """
        Test order by nulls first/last modifiers
        """

        self.assertSql("orderby", "select text from txtai order by text nulls last", "text nulls last")
        self.assertSql("orderby", "select text from txtai order by text nulls first", "text nulls first")
        self.assertSql("orderby", "select text from txtai order by text desc nulls last", "text desc nulls last")
        self.assertSql("orderby", "select text from txtai order by text asc nulls first", "text asc nulls first")
        self.assertSql("orderby", "select text from txtai order by lower(text) nulls last", "lower(text) nulls last")

        # Nulls modifiers are not column references, the query runs as typed
        self.db.search("select text from txtai order by text nulls last")

        # Select clauses don't have nulls modifiers, this is a column named nulls with an alias
        self.assertSql("select", "select nulls first from txtai", "json_extract(data, '$.nulls') first")

    def testSelectBasic(self):
        """
        Test basic select clauses
        """

        self.assertSql("select", "select id, indexid, tags from txtai", "s.id, s.indexid, s.tags")
        self.assertSql("select", "select id, indexid, flag from txtai", "s.id, s.indexid, json_extract(data, '$.flag') as \"flag\"")
        self.assertSql("select", "select id, indexid, a.b.c from txtai", "s.id, s.indexid, json_extract(data, '$.a.b.c') as \"a.b.c\"")
        self.assertSql("select", "select 'id', [id], (id) from txtai", "'id', s.id, (s.id)")
        self.assertSql("select", "select * from txtai", "*")

    def testSelectCompound(self):
        """
        Test compound select clauses
        """

        self.assertSql("select", "select a + 1 from txtai", "json_extract(data, '$.a') + 1 as \"a + 1\"")
        self.assertSql("select", "select 1 * a from txtai", "1 * json_extract(data, '$.a') as \"1 * a\"")
        self.assertSql("select", "select a/1 from txtai", "json_extract(data, '$.a') / 1 as \"a / 1\"")
        self.assertSql("select", "select avg(a-b) from txtai", "avg(json_extract(data, '$.a') - json_extract(data, '$.b')) as \"avg(a - b)\"")
        self.assertSql("select", "select distinct(text) from txtai", "distinct(text)")
        self.assertSql("select", "select id, score, (a/2)*3 from txtai", "s.id, score, (json_extract(data, '$.a') / 2) * 3 as \"(a / 2) * 3\"")
        self.assertSql("select", "select id, score, (a/2*3) from txtai", "s.id, score, (json_extract(data, '$.a') / 2 * 3) as \"(a / 2 * 3)\"")
        self.assertSql(
            "select",
            "select func(func2(indexid + 1), a) from txtai",
            "func(func2(s.indexid + 1), json_extract(data, '$.a')) as \"func(func2(indexid + 1), a)\"",
        )
        self.assertSql("select", "select func(func2(indexid + 1), a) a from txtai", "func(func2(s.indexid + 1), json_extract(data, '$.a')) a")
        self.assertSql(
            "select",
            "select round((a + b) / 2.0, 1) r from txtai",
            "round((json_extract(data, '$.a') + json_extract(data, '$.b')) / 2.0, 1) r",
        )
        self.assertSql(
            "select",
            "select round(a * (b + c), 1) r from txtai",
            "round(json_extract(data, '$.a') * (json_extract(data, '$.b') + json_extract(data, '$.c')), 1) r",
        )
        self.assertSql("select", "select 'prefix' || id from txtai", "'prefix' || s.id as \"'prefix' || id\"")
        self.assertSql("select", "select 'prefix' || id id from txtai", "'prefix' || s.id id")
        self.assertSql("select", "select 'prefix' || a a from txtai", "'prefix' || json_extract(data, '$.a') a")
        self.assertSql("select", "select a = 1 and b = 2 x from txtai", "json_extract(data, '$.a') = 1 and json_extract(data, '$.b') = 2 x")
        self.assertSql("select", "select -a as neg_a from txtai", "- json_extract(data, '$.a') as neg_a")
        self.assertSql("select", "select -a from txtai", "- json_extract(data, '$.a') as \"- a\"")
        self.assertSql("select", "select -a, b as my_b from txtai", "- json_extract(data, '$.a') as \"- a\", json_extract(data, '$.b') as my_b")

    def testSimilar(self):
        """
        Test similar functions
        """

        prefix = "select * from txtai "

        self.assertSql("where", prefix + "where similar('abc')", "__SIMILAR__0")
        self.assertSql("similar", prefix + "where similar('abc')", [["abc"]])

        self.assertSql("where", prefix + "where similar('abc') AND id = 1", "__SIMILAR__0 AND s.id = 1")
        self.assertSql("similar", prefix + "where similar('abc')", [["abc"]])

        self.assertSql("where", prefix + "where similar('abc') and similar('def')", "__SIMILAR__0 and __SIMILAR__1")
        self.assertSql("similar", prefix + "where similar('abc') and similar('def')", [["abc"], ["def"]])

        self.assertSql("where", prefix + "where similar('abc', 1000)", "__SIMILAR__0")
        self.assertSql("similar", prefix + "where similar('abc', 1000)", [["abc", "1000"]])

        self.assertSql("where", prefix + "where similar('abc', 1000) and similar('def', 10)", "__SIMILAR__0 and __SIMILAR__1")
        self.assertSql("similar", prefix + "where similar('abc', 1000) and similar('def', 10)", [["abc", "1000"], ["def", "10"]])

        self.assertSql("similar", prefix + 'where similar("don\'t stop")', [["don't stop"]])
        self.assertSql("similar", prefix + "where similar('say \"hi\"')", [['say "hi"']])

        # Escaped quotes in single-quoted literals are unescaped
        self.assertSql("similar", prefix + "where similar('don''t stop')", [["don't stop"]])
        self.assertSql("similar", prefix + "where similar('don''t', 100, 'users'' index')", [["don't", "100", "users' index"]])
        self.assertSql("similar", prefix + "where similar('a''''b') and similar(\"a''b\")", [["a''b"], ["a''b"]])

        self.assertSql("where", prefix + "where coalesce(similar('abc'), similar('abc'))", "coalesce(__SIMILAR__0, __SIMILAR__1)")
        self.assertSql("similar", prefix + "where coalesce(similar('abc'), similar('abc'))", [["abc"], ["abc"]])

        self.assertSql("where", prefix + "where similar('')", "__SIMILAR__0")
        self.assertSql("similar", prefix + "where similar('')", [[""]])

    def testStatementWhitespace(self):
        """
        Test insignificant whitespace around SQL tokens and a trailing semicolon is accepted
        """

        self.assertSql("select", "select id from  txtai", "s.id")
        self.assertSql("select", "select id from txtai; ", "s.id")
        self.assertSql("select", "select id from txtai;\n", "s.id")
        self.assertSql("select", " ; select id from txtai", "s.id")

    def testUnicode(self):
        """
        Test names with non-ASCII characters
        """

        prefix = "select * from txtai "

        # Columns
        self.assertSql("select", "select größe from txtai", "json_extract(data, '$.größe') as \"größe\"")
        self.assertSql("select", "select id, 标题 from txtai", "s.id, json_extract(data, '$.标题') as \"标题\"")
        self.assertSql("select", "select max(größe) from txtai", "max(json_extract(data, '$.größe')) as \"max(größe)\"")
        self.assertSql(
            "where", prefix + "where größe >= 5 and 标题 = 'é'", "json_extract(data, '$.größe') >= 5 and json_extract(data, '$.标题') = 'é'"
        )
        self.assertSql("orderby", prefix + "order by größe desc", "json_extract(data, '$.größe') desc")

        # Combining marks are part of the name
        self.assertSql("where", prefix + "where हिन्दी = 1", "json_extract(data, '$.हिन्दी') = 1")

        # Brackets, aliases and bind parameters
        self.assertSql("select", "select [größe cm] from txtai", "json_extract(data, '$.größe cm') as \"größe cm\"")
        self.assertSql("select", "select text as título from txtai", "text as título")
        self.assertSql("orderby", "select text as título from txtai order by título", "título")
        self.assertSql("where", prefix + "where a = :größe", "json_extract(data, '$.a') = :größe")

        # Unquoted similar parameters
        self.assertSql("similar", prefix + "where similar(größe, 5)", [["größe", "5"]])

    def testUnterminated(self):
        """
        Test unterminated clauses
        """

        # Unterminated bracket expressions
        with self.assertRaises(SQLError):
            self.db.search("select [a from txtai")

        with self.assertRaises(SQLError):
            self.db.search("select avg([a) from txtai")

        with self.assertRaises(SQLError):
            self.db.search("select [a[0] from txtai")

        # Unterminated function expressions
        with self.assertRaises(SQLError):
            self.db.search("select func(a from txtai")

        with self.assertRaises(SQLError):
            self.db.search("select * from txtai where coalesce(a")

        # Unterminated similar clause
        with self.assertRaises(SQLError):
            self.db.search("select * from txtai where similar('abc'")

        # Empty select components (stray commas) raised IndexError
        with self.assertRaises(SQLError):
            self.db.search("select a,,b from txtai")

        with self.assertRaises(SQLError):
            self.db.search("select ,a from txtai")

        # A trailing AS with no alias name raised TypeError
        with self.assertRaises(SQLError):
            self.db.search("select a as from txtai")

        # The alias keyword is matched in any case, so the parser catches the dangling AS however it
        # is typed. Without this the statement still fails, but on the database's own syntax error.
        for statement in ["select a AS from txtai", "select a As from txtai", "select a as b, c AS from txtai"]:
            with self.assertRaisesRegex(SQLError, "Missing alias name"):
                self.db.search(statement)

    def testUpper(self):
        """
        Test SQL statements are case insensitive
        """

        self.assertSql("groupby", "SELECT * FROM TXTAI WHERE a = 1 GROUP BY id", "s.id")
        self.assertSql("orderby", "SELECT * FROM TXTAI WHERE a = 1 ORDER BY id", "s.id")

    def testWhereBasic(self):
        """
        Test basic where clauses
        """

        prefix = "select * from txtai "

        self.assertSql("where", prefix + "where a = b", "json_extract(data, '$.a') = json_extract(data, '$.b')")
        self.assertSql("where", prefix + "where abc = def", "json_extract(data, '$.abc') = json_extract(data, '$.def')")
        self.assertSql("where", prefix + "where a = b.value", "json_extract(data, '$.a') = json_extract(data, '$.b.value')")
        self.assertSql("where", prefix + "where a = 1", "json_extract(data, '$.a') = 1")
        self.assertSql("where", prefix + "WHERE 1 = a", "1 = json_extract(data, '$.a')")
        self.assertSql("where", prefix + "WHERE a LIKE 'abc'", "json_extract(data, '$.a') LIKE 'abc'")
        self.assertSql("where", prefix + "WHERE a NOT LIKE 'abc'", "json_extract(data, '$.a') NOT LIKE 'abc'")
        self.assertSql("where", prefix + "WHERE a IN (1, 2, 3, b)", "json_extract(data, '$.a') IN (1, 2, 3, json_extract(data, '$.b'))")
        self.assertSql("where", prefix + "WHERE a is not null", "json_extract(data, '$.a') is not null")
        self.assertSql("where", prefix + "where a = true", "json_extract(data, '$.a') = true")
        self.assertSql("where", prefix + "WHERE a is not FALSE", "json_extract(data, '$.a') is not FALSE")
        self.assertSql("where", prefix + "WHERE score >= 0.15", "score >= 0.15")
        self.assertSql("where", prefix + "where a > 1e3", "json_extract(data, '$.a') > 1e3")
        self.assertSql("where", prefix + "where a > 1.5E+3 and b < 2e-3", "json_extract(data, '$.a') > 1.5E+3 and json_extract(data, '$.b') < 2e-3")
        self.assertSql("where", prefix + "where a > .5e-3 and x1e-3 > 1", "json_extract(data, '$.a') > .5e-3 and json_extract(data, '$.x1e') - 3 > 1")
        self.assertSql("select", "select 1e-3 as x from txtai", "1e-3 as x")

        # Signed number directly after an operator
        self.assertSql("where", prefix + "where a=-1", "json_extract(data, '$.a') = - 1")
        self.assertSql("where", prefix + "where a>=-1 and b<-2", "json_extract(data, '$.a') >= - 1 and json_extract(data, '$.b') < - 2")
        self.assertSql("where", prefix + "where a--1 > 0", "json_extract(data, '$.a') - - 1 > 0")
        self.assertSql("where", prefix + "where a=-1e-3", "json_extract(data, '$.a') = - 1e-3")
        self.assertSql("where", prefix + "where a=--1", "json_extract(data, '$.a') = - - 1")
        self.assertSql("select", "select a*-1 as x from txtai", "json_extract(data, '$.a') * - 1 as x")

        # SQLite operators and keywords
        self.assertSql("where", prefix + "where a == 1", "json_extract(data, '$.a') == 1")
        self.assertSql("where", prefix + "where a==b and id == 1", "json_extract(data, '$.a') == json_extract(data, '$.b') and s.id == 1")
        self.assertSql("where", prefix + "where a glob 'a*'", "json_extract(data, '$.a') glob 'a*'")
        self.assertSql("where", prefix + "where a NOT GLOB 'a*'", "json_extract(data, '$.a') NOT GLOB 'a*'")
        self.assertSql("where", prefix + "where a regexp 'a'", "json_extract(data, '$.a') regexp 'a'")
        self.assertSql("where", prefix + "where a like 'a!%' escape '!'", "json_extract(data, '$.a') like 'a!%' escape '!'")
        self.assertSql("where", prefix + "where a = 'A' collate nocase", "json_extract(data, '$.a') = 'A' collate nocase")
        self.assertSql("where", prefix + "where a collate nocase = b", "json_extract(data, '$.a') collate nocase = json_extract(data, '$.b')")
        self.assertSql("orderby", prefix + "order by a collate nocase desc", "json_extract(data, '$.a') collate nocase desc")

    def testWhereCompound(self):
        """
        Test compound where clauses
        """

        prefix = "select * from txtai "

        self.assertSql("where", prefix + "where a > (b + 1)", "json_extract(data, '$.a') > (json_extract(data, '$.b') + 1)")
        self.assertSql("where", prefix + "where a > func('abc')", "json_extract(data, '$.a') > func('abc')")
        self.assertSql(
            "where", prefix + "where (id = 1 or id = 2) and a like 'abc'", "(s.id = 1 or s.id = 2) and json_extract(data, '$.a') like 'abc'"
        )
        self.assertSql(
            "where",
            prefix + "where a > f(d(b, c, 1),1)",
            "json_extract(data, '$.a') > f(d(json_extract(data, '$.b'), json_extract(data, '$.c'), 1), 1)",
        )
        self.assertSql("where", prefix + "where (id = 1 AND id = 2) OR indexid = 3", "(s.id = 1 AND s.id = 2) OR s.indexid = 3")
        self.assertSql("where", prefix + "where f(id) = b(id)", "f(s.id) = b(s.id)")
        self.assertSql("where", prefix + "WHERE f(id)", "f(s.id)")
        self.assertSql(
            "where",
            prefix + "where not active and text collate nocase",
            "not json_extract(data, '$.active') and text collate nocase",
        )

    def assertSql(self, clause, query, expected):
        """
        Helper method to assert a query clause is as expected.

        Args:
            clause: clause to select
            query: input query
            expected: expected transformed query value
        """

        self.assertEqual(self.sql(query)[clause], expected)
