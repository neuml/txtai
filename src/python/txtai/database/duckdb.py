"""
DuckDB module
"""

import os
import re

from typing import get_type_hints
from tempfile import TemporaryDirectory

# Conditional import
try:
    import duckdb

    DUCKDB = True
except ImportError:
    DUCKDB = False

from .embedded import Embedded
from .schema import Statement
from .sql import SQLError, Token


class DuckDB(Embedded):
    """
    Database instance backed by DuckDB.
    """

    # Delete single document and object
    DELETE_DOCUMENT = "DELETE FROM documents WHERE id = ?"
    DELETE_OBJECT = "DELETE FROM objects WHERE id = ?"

    # Added to errors that abort the transaction
    FAILURE = "This error aborted the DuckDB transaction. Unsaved changes are lost and the transaction has been rolled back."

    def __init__(self, config):
        super().__init__(config)

        if not DUCKDB:
            raise ImportError('DuckDB is not available - install "database" extra to enable')

    def save(self, path):
        # Saving to the current path commits, which ends the transaction
        committed = self.path == path

        # Call parent method
        super().save(path)

        # Start a new transaction, so that later changes are only persisted by the next save
        if committed:
            self.connection.begin()

    def execute(self, function, *args):
        try:
            # Call parent method with DuckDB compatible arguments
            return super().execute(function, *self.formatargs(args))
        except SQLError as e:
            # Reset the transaction
            self.reset()

            # Runtime errors abort the transaction. DuckDB has no savepoints, so it can't be recovered without a rollback.
            raise SQLError(f"{e}\n\n{DuckDB.FAILURE}") from None

    def reset(self):
        """
        Rolls back the current transaction and starts a new one, which lets the instance recover from an aborted transaction.
        """

        try:
            self.connection.rollback()
        except duckdb.TransactionException:  # pylint: disable=I1101
            # Nothing to roll back, a failed statement outside of a transaction doesn't abort anything
            return

        # Reset connection
        self.connection.begin()

        # Re-initialize session, temporary tables are rolled back with the transaction that created them
        self.session(connection=self.connection)

        # Recreate tables - covers rollback with a temporary database
        if not self.connection.execute("SELECT 1 FROM duckdb_tables() WHERE NOT temporary").fetchone():
            self.createtables()
            self.createindexes()

    def query(self, query, limit, parameters, indexids):
        # Copy the query since literal rewriting only applies to this execution
        query = query.copy()

        # Rewrite numeric literals in clauses that can contain comparisons. Grouping, ordering and limits are left unchanged.
        for clause in ("select", "where", "having"):
            if isinstance(query.get(clause), str):
                query[clause] = self.literaltypes(query[clause])

        return super().query(query, limit, parameters, indexids)

    def literaltypes(self, clause):
        """
        Rewrites integer literals in json_extract_string comparisons as DOUBLE literals.

        DuckDB's legacy implicit casting rounds VARCHAR values when comparing them to integer literals. DOUBLE literals
        preserve decimal JSON values such as 1.5. Function arguments and integer literals outside the exact DOUBLE
        range are left unchanged.

        Args:
            clause: SQL clause to rewrite

        Returns:
            rewritten SQL clause
        """

        function = self.jsonprefix().partition("(")[0].lower()
        if function not in clause.lower():
            return clause

        tokens, _ = self.sql.tokenize(clause)
        if not any(token.lower() == function and Token.get(tokens, x + 1) == "(" for x, token in enumerate(tokens)):
            return clause

        depths = self._depths(tokens)
        functionargs = self._functionargs(tokens)

        for x, token in enumerate(tokens):
            operator = token.lower()
            if operator == "between":
                self._between(tokens, depths, functionargs, x, function)
            elif operator == "in":
                self._inlist(tokens, depths, functionargs, x, function)
            elif token in ("=", "==", "!=", "<>", "<", "<=", ">", ">="):
                self._comparison(tokens, depths, functionargs, x, function)

        return self.sql.expression.buildtext(tokens)

    @staticmethod
    def _depths(tokens):
        # Track parenthesis depth before each token
        depths, depth = [], 0
        for token in tokens:
            depths.append(depth)
            if token == "(":
                depth += 1
            elif token == ")":
                depth -= 1

        return depths

    @staticmethod
    def _functionargs(tokens):
        # Mark tokens inside function calls, including nested type parameters such as decimal(10, 2)
        masked, depth = [False] * len(tokens), 0
        keywords = ("in", "as", "values", "over", "filter", "select", "where", "having", "on", "using")
        for x, token in enumerate(tokens):
            if token == "(":
                if depth or (x and Token.iscolumn(tokens[x - 1]) and tokens[x - 1].lower() not in keywords):
                    depth += 1
                    masked[x] = True
            else:
                masked[x] = depth > 0
                if token == ")" and depth:
                    depth -= 1

        return masked

    @staticmethod
    def _range(tokens, depths, index, direction):
        # Find the operand range adjacent to an operator without crossing grouping or boolean boundaries
        depth = depths[index]
        boundaries = {
            "and",
            "or",
            "then",
            "else",
            "when",
            "end",
            ",",
            "=",
            "==",
            "!=",
            "<>",
            "<",
            "<=",
            ">",
            ">=",
            "between",
            "in",
            "not",
            "as",
            "is",
            "like",
            "glob",
            "regexp",
            "collate",
        }
        x = index + direction
        while 0 <= x < len(tokens):
            if depths[x] < depth or (depths[x] == depth and (tokens[x].lower() in boundaries or (direction > 0 and tokens[x] == ")"))):
                break
            x += direction

        return (x + 1, index) if direction < 0 else (index + 1, x)

    @staticmethod
    def _hasjson(tokens, start, end, function):
        return any(tokens[x].lower() == function and Token.get(tokens, x + 1) == "(" for x in range(start, end))

    @staticmethod
    def _rewrite(tokens, functionargs, ranges):
        for start, end in ranges:
            for x in range(start, end):
                token = tokens[x]
                if not functionargs[x] and re.fullmatch(r"[0-9]+", token):
                    digits = token.lstrip("0") or "0"
                    if len(digits) <= 16 and int(digits) <= 2**53:
                        tokens[x] = f"{token}e0"

    @classmethod
    def _leftoperand(cls, tokens, depths, index):
        # Include an adjacent NOT in NOT IN/NOT BETWEEN expressions
        if index and tokens[index - 1].lower() == "not":
            index -= 1
        return cls._range(tokens, depths, index, -1)

    @classmethod
    def _comparison(cls, tokens, depths, functionargs, index, function):
        left = cls._leftoperand(tokens, depths, index)
        right = cls._range(tokens, depths, index, 1)
        if cls._hasjson(tokens, *left, function) or cls._hasjson(tokens, *right, function):
            cls._rewrite(tokens, functionargs, (left, right))

    @classmethod
    def _between(cls, tokens, depths, functionargs, index, function):
        left = cls._leftoperand(tokens, depths, index)
        depth = depths[index]
        separator = next((x for x in range(index + 1, len(tokens)) if depths[x] == depth and tokens[x].lower() == "and"), None)
        if separator is None:
            return

        lower = (index + 1, separator)
        upper = cls._range(tokens, depths, separator, 1)
        ranges = (left, lower, upper)
        if any(cls._hasjson(tokens, start, end, function) for start, end in ranges):
            cls._rewrite(tokens, functionargs, ranges)

    @classmethod
    def _inlist(cls, tokens, depths, functionargs, index, function):
        left = cls._leftoperand(tokens, depths, index)
        if index + 1 >= len(tokens) or tokens[index + 1] != "(":
            return

        start, depth = index + 1, depths[index + 1] + 1
        end = next((x for x in range(start + 1, len(tokens)) if tokens[x] == ")" and depths[x] == depth), None)
        if end is None:
            return

        ranges = [left]
        element = start + 1
        for x in range(start + 1, end + 1):
            if x == end or (tokens[x] == "," and depths[x] == depth):
                ranges.append((element, x))
                element = x + 1

        if any(cls._hasjson(tokens, start, end, function) for start, end in ranges):
            cls._rewrite(tokens, functionargs, ranges)

    def insertdocument(self, uid, data, tags, entry):
        # Delete existing document
        self.cursor.execute(DuckDB.DELETE_DOCUMENT, [uid])

        # Call parent method
        super().insertdocument(uid, data, tags, entry)

    def insertobject(self, uid, data, tags, entry):
        # Delete existing object
        self.cursor.execute(DuckDB.DELETE_OBJECT, [uid])

        # Call parent method
        super().insertobject(uid, data, tags, entry)

    def connect(self, path=":memory:"):
        # Create connection, enable implicit string-to-number casting and start a transaction
        # pylint: disable=I1101
        connection = duckdb.connect(path)
        connection.execute("SET old_implicit_casting = true")
        connection.begin()

        return connection

    def getcursor(self):
        return self.connection

    def jsonprefix(self):
        # Return json column prefix
        return "json_extract_string(data"

    def jsoncolumn(self, name):
        # Generate json column using json_extract function
        return f"json_extract_string(data, '$.{name}')"

    def rows(self):
        # Iteratively retrieve and yield rows
        batch = 256
        rows = self.cursor.fetchmany(batch)
        while rows:
            yield from rows
            rows = self.cursor.fetchmany(batch)

    def addfunctions(self):
        self.loadfunctions(self.connection)

    def copy(self, path):
        # Delete existing file, if necessary
        if os.path.exists(path):
            os.remove(path)

        # Create database connection
        # pylint: disable=I1101
        connection = duckdb.connect(path)

        # List of tables
        tables = ["documents", "objects", "sections"]

        with TemporaryDirectory() as directory:
            # Export existing tables
            for table in tables:
                self.connection.execute(f"COPY {table} TO '{directory}/{table}.parquet' (FORMAT parquet)")

            # Create initial schema
            for schema in [Statement.CREATE_DOCUMENTS, Statement.CREATE_OBJECTS, Statement.CREATE_SECTIONS % "sections"]:
                connection.execute(schema)

            # Import tables into new schema
            for table in tables:
                connection.execute(f"COPY {table} FROM '{directory}/{table}.parquet' (FORMAT parquet)")

            # Copy functions
            self.loadfunctions(connection)

            # Copy indexes
            for (sql,) in self.connection.execute("SELECT sql FROM duckdb_indexes()").fetchall():
                connection.execute(sql)

            # Sync data to database file
            connection.execute("CHECKPOINT")

        # Enable implicit string-to-number casting and start transaction
        connection.execute("SET old_implicit_casting = true")
        connection.begin()

        return connection

    def formatargs(self, args):
        """
        DuckDB doesn't support named parameters. This method replaces named parameters with question marks
        and makes parameters a list.

        Args:
            args: input arguments

        Returns:
            DuckDB compatible args
        """

        if args and len(args) > 1:
            # Unpack query args
            query, parameters = args

            # Match all named parameters in a single pass, so values are listed in the order they appear in the query
            #   - Match on a word boundary, bind parameters can be followed by any non-word character, i.e. `in (:x)`
            params = []
            if parameters:
                pattern = r"\:(" + "|".join(re.escape(key) for key in parameters) + r")\b"
                params = [parameters[match.group(1)] for match in re.finditer(pattern, query)]
                query = re.sub(pattern, "?", query)

            # Repack query and parameter list
            args = (query, params)

        return args

    def loadfunctions(self, connection):
        """
        Load database functions.

        Args:
            connection: connection to create functions
        """

        if self.functions and connection:
            for name, _, fn, deterministic in self.functions:
                # Create function if it doesn't already exist
                result = connection.execute("SELECT 1 FROM duckdb_functions() WHERE function_name = ?", [name]).fetchone()
                if not result:
                    # Get function type hints
                    hints = get_type_hints(fn)

                    # Create database functions
                    connection.create_function(
                        name, fn, return_type=hints.get("return", str), side_effects=not deterministic if deterministic is not None else False
                    )
