"""
Aggregate module
"""

import itertools
import operator

from functools import partial

from .base import SQL
from .error import SQLError
from .token import Token


class Aggregate(SQL):
    """
    Aggregates partial results from queries. Partial results come from queries when working with sharded indexes.
    """

    def __init__(self, database=None):
        # Always return token lists as this method requires them
        super().__init__(database, True)

    def __call__(self, query, results):
        """
        Analyzes query results, combines aggregate function results and applies ordering.

        Args:
            query: input query
            results: query results

        Returns:
            aggregated query results
        """

        # Parse query
        query = super().__call__(query)

        # Check if this is a SQL query with results. A sharded query that matches
        # nothing across all shards yields empty results, so guard before indexing.
        if "select" in query and results:
            # Get list of unique and aggregate columns. If no aggregate columns or order by found, skip
            columns = list(results[0].keys())
            expressions = self.expressions(query, columns)
            aggcolumns = self.aggcolumns(columns, expressions)

            # Each shard returns its own copy of a group or distinct row, merge them into a single row
            tokens = query["select"][0].split() if query["select"] else []
            distinct = bool(tokens) and Token.isdistinct(tokens[0])
            grouped = query["groupby"] and all(
                any(self.matches(name, x, column, expressions) for x, column in enumerate(columns)) for name in query["groupby"]
            )
            if aggcolumns or grouped or distinct or query["orderby"]:
                # Merge aggregate columns and groups
                if aggcolumns or grouped:
                    results = self.aggregate(query, results, columns, expressions, aggcolumns)

                # Remove duplicate rows
                if distinct:
                    results = self.distinct(results)

                # Sort results and return
                return self.orderby(query, results, columns, expressions) if query["orderby"] else self.defaultsort(results)

        # Otherwise, run default sort
        return self.defaultsort(results)

    def expressions(self, query, columns):
        """
        Maps each result column to the select expression it holds. Aliased columns are returned under the alias name,
        so they are mapped to the expression before the alias. All other columns map to themselves.

        Args:
            query: parsed query
            columns: list of result columns

        Returns:
            {column: expression}
        """

        aliases = {}
        for alias, index in query.get("aliases", {}).items():
            # Remove the alias name and the optional alias keyword from the select expression
            tokens, _ = self.tokenize(query["select"][index])
            tokens = tokens[:-1]
            if tokens and Token.isaliastoken(tokens[-1]):
                tokens = tokens[:-1]

            aliases[alias] = self.expression.buildtext(tokens)

        return {column: aliases.get(Token.normalize(column), column) for column in columns}

    def aggcolumns(self, columns, expressions):
        """
        Filters columns for columns that have an aggregate function call.

        Args:
            columns: list of columns
            expressions: {column: expression}

        Returns:
            list of aggregate columns
        """

        aggregates = {}
        for column in columns:
            # Match function names case-insensitively but keep the column name as returned
            name = expressions[column].lower()

            # Normalize whitespace before GROUP_CONCAT's opening parenthesis without a regex
            if name.startswith("group_concat"):
                function, paren, args = name.partition("(")
                if paren and function.strip() == "group_concat":
                    name = f"group_concat({args}"

            if name.startswith(("count(", "sum(", "total(")):
                aggregates[column] = sum
            elif name.startswith("max("):
                aggregates[column] = partial(max, key=self.sortkey)
            elif name.startswith("min("):
                aggregates[column] = partial(min, key=self.sortkey)
            elif name.startswith("avg("):
                aggregates[column] = self.avg
            elif name.startswith("group_concat("):
                window, separator, error = self.groupconcatargs(expressions[column])
                if not window:
                    aggregates[column] = partial(self.groupconcat, separator, error)

        return aggregates

    def groupconcatargs(self, expression):
        """
        Resolves a GROUP_CONCAT expression once when building its partial combiner.

        Args:
            expression: GROUP_CONCAT select expression

        Returns:
            (window, separator, error) tuple. Window expressions return (True, None, None).
            Otherwise separator is the resolved literal and error is any multi-partial merge error.
        """

        tokens, _ = self.tokenize(expression)
        if any(token.lower() == "over" for token in tokens):
            return True, None, None

        # DISTINCT and inner ORDER BY cannot be reconstructed from partial strings.
        distinct = any(Token.isdistinct(token) for token in tokens)
        ordered = any(token.lower() == "order" and (Token.get(tokens, x + 1) or "").lower() == "by" for x, token in enumerate(tokens))
        if distinct or ordered:
            return False, None, "GROUP_CONCAT with DISTINCT or ORDER BY is not supported when combining partial results"

        separator = ","
        parens = brackets = 0
        for x, token in enumerate(tokens):
            if token == "(":
                parens += 1
            elif token == ")":
                parens -= 1
            elif token == "[":
                brackets += 1
            elif token == "]":
                brackets -= 1
            elif token == "," and parens == 1 and brackets == 0:
                separator = Token.get(tokens, x + 1)
                if not separator or not (separator.startswith(("'", '"')) and separator.endswith(separator[0])):
                    return False, None, "GROUP_CONCAT separator must be a string literal to combine partial results"

                nexttoken = Token.get(tokens, x + 2)
                if nexttoken is None or (
                    nexttoken != ")" and not (nexttoken.lower() == "order" and (Token.get(tokens, x + 3) or "").lower() == "by")
                ):
                    return False, None, "GROUP_CONCAT separator must be a string literal to combine partial results"

                separator = separator[1:-1].replace(separator[0] * 2, separator[0])
                break

        return False, separator, None

    def groupconcat(self, separator, error, values):
        """
        Combines partial GROUP_CONCAT values using pre-resolved expression parameters.

        Args:
            separator: literal separator resolved when building the combiner
            error: multi-partial merge error resolved when building the combiner, or None
            values: partial values to combine

        Returns:
            combined string
        """

        if len(values) == 1:
            return values[0]

        if error:
            raise SQLError(error)

        return separator.join(values)

    def avg(self, column, values, counts):
        """
        Combines per-shard/per-group average values into a single average, weighted by a
        matching count(col) column when one was selected. count(col) only counts the rows where
        col is not NULL, which are the rows avg(col) is computed over. Without it, there is no way
        to recombine the averages correctly, so this raises instead of returning a wrong number.

        Args:
            column: avg column name
            values: list of per-shard/per-group average values
            counts: list of matching count(col) values, or None

        Returns:
            combined average
        """

        if len(values) == 1:
            return values[0]

        if not counts or sum(counts) == 0:
            raise SQLError(f"{column} requires a count({column[4:]} column to combine results from multiple shards")

        return sum(value * count for value, count in zip(values, counts)) / sum(counts)

    def aggregate(self, query, results, columns, expressions, aggcolumns):
        """
        Merges aggregate columns in results.

        Args:
            query: input query
            results: query results
            columns: list of select columns
            expressions: {column: expression}
            aggcolumns: list of aggregate columns

        Returns:
            results with aggregates merged
        """

        # Group data, if necessary
        if query["groupby"]:
            results = self.groupby(query, results, columns, expressions)
        else:
            results = [results]

        # Map each avg(col) column to its count(col) column, the non-NULL row count used to weight it
        # SQL identifiers are case-insensitive, so match the column name inside the
        # parentheses without regard to case, like the function name matching above.
        countnames = {expressions[column][6:].lower(): column for column in columns if expressions[column].lower().startswith("count(")}
        countcolumns = {
            column: countnames.get(expressions[column][4:].lower()) for column in aggcolumns if expressions[column].lower().startswith("avg(")
        }

        # Compute column values
        rows = []
        for result in results:
            # Calculate/copy column values
            row = {}
            for column in columns:
                if column in aggcolumns:
                    # Calculate aggregate value, skip NULLs from shards with no matching rows
                    matches = [r for r in result if r[column] is not None]
                    countcolumn = countcolumns.get(column)
                    values, counts = [r[column] for r in matches], [r[countcolumn] for r in matches] if countcolumn else None
                    if not values:
                        row[column] = None
                    elif column in countcolumns:
                        row[column] = self.avg(expressions[column], values, counts)
                    else:
                        row[column] = aggcolumns[column](values)
                else:
                    # Non aggregate column value repeat, use first value
                    row[column] = result[0][column]

            # Add row using original query columns
            rows.append(row)

        return rows

    def groupby(self, query, results, columns, expressions):
        """
        Groups results using query group by clause.

        Args:
            query: input query
            results: query results
            columns: list of select columns
            expressions: {column: expression}

        Returns:
            results grouped using group by clause
        """

        # Group by columns are matched by column name, by the expression an alias names or by column position
        groupby = [column for x, column in enumerate(columns) if any(self.matches(name, x, column, expressions) for name in query["groupby"])]
        if groupby:
            # Order by storage class, keeping integer and real values comparable
            results = sorted(results, key=lambda row: [self.sortkey(row[column]) for column in groupby])
            return [list(value) for _, value in itertools.groupby(results, operator.itemgetter(*groupby))]

        return [results]

    def distinct(self, results):
        """
        Removes duplicate rows from results, keeping the first occurrence of each row.

        Args:
            results: query results

        Returns:
            unique results
        """

        unique = []
        for row in results:
            if row not in unique:
                unique.append(row)

        return unique

    def orderby(self, query, results, columns, expressions):
        """
        Applies an order by clause to results.

        Args:
            query: input query
            results: query results
            columns: list of select columns
            expressions: {column: expression}

        Returns:
            results ordered using order by clause
        """

        # Sort in reverse order
        for clause in query["orderby"][::-1]:
            clause, reverse, last = Token.sortorder(clause)

            # Match order by column by column name, by the expression an alias names or by column position
            column = next((column for x, column in enumerate(columns) if self.matches(clause, x, column, expressions)), None)

            # Order by columns must be in select clause
            if column:
                # Compare NULLs before values. Descending sorts reverse this comparison.
                nulls = last != reverse
                results = sorted(
                    results, key=lambda row, column=column, nulls=nulls: ((row[column] is None) == nulls, self.sortkey(row[column])), reverse=reverse
                )

        return results

    def matches(self, name, index, column, expressions):
        """
        Checks if a group by or order by term references a result column. A term matches the column name or the
        expression an alias names, case-insensitively. An integer term is a 1-based column position, like in SQL.

        Args:
            name: group by or order by term
            index: column index
            column: column name
            expressions: {column: expression}

        Returns:
            True if the term references the column, False otherwise
        """

        name = name.lower()
        if name.isdigit():
            return int(name) == index + 1

        return name in (column.lower(), expressions[column].lower())

    def sortkey(self, value):
        """
        Gets a comparison key using NULL, number, text and blob storage order.

        Args:
            value: SQL value

        Returns:
            storage class and original value
        """

        if value is None:
            return (0, value)
        if isinstance(value, str):
            return (2, value)
        if isinstance(value, bytes):
            return (3, value)
        return (1, value)

    def defaultsort(self, results):
        """
        Default sorting algorithm for results. Sorts by score descending, if available.

        Args:
            results: query results

        Returns:
            results ordered by score descending
        """

        # Sort standard query using score column, if present
        if results and "score" in results[0]:
            return sorted(results, key=lambda x: self.sortkey(x["score"]), reverse=True)

        return results
