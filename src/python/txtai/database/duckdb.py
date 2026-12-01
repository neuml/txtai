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
from .sql import SQLError


class DuckDB(Embedded):
    """
    Database instance backed by DuckDB.
    """

    # Delete single document and object
    DELETE_DOCUMENT = "DELETE FROM documents WHERE id = ?"
    DELETE_OBJECT = "DELETE FROM objects WHERE id = ?"

    # Added to errors that abort the transaction
    ABORTED = (
        "This error aborted the DuckDB transaction. Unsaved changes are lost and later operations fail until the index is loaded or built again."
    )

    # Query clauses that can compare JSON fields with numbers
    NUMERIC_CLAUSES = ["select", "where", "groupby", "having", "orderby"]

    # JSON field expression, numeric literal or bind parameter, operators and the cast applied to JSON fields
    JSON_FIELD = r"json_extract_string\(data, '\$\.[^']*'\)"
    NUMBER = r"(?<![\w.:])(?:-\s*)?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?(?![\w.])|:\w+"
    OPERATOR = r"<>|!=|>=|<=|=|<|>|\+|-|\*|/|%"
    NUMERIC_CAST = "TRY_CAST({} AS DOUBLE)"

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
            # Runtime errors abort the transaction. DuckDB has no savepoints, so it can't be recovered without a rollback.
            raise SQLError(f"{e}\n\n{DuckDB.ABORTED}") from None

    def query(self, query, limit, parameters, indexids):
        # Cast JSON fields that are used as numbers, without modifying the input query
        query = {
            name: self.castnumeric(clause, parameters) if name in DuckDB.NUMERIC_CLAUSES and isinstance(clause, str) else clause
            for name, clause in query.items()
        }

        # Call parent method
        return super().query(query, limit, parameters, indexids)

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
        # Create connection and start a transaction
        # pylint: disable=I1101
        connection = duckdb.connect(path)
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

        # Start transaction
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

    def castnumeric(self, clause, parameters):
        """
        Casts JSON fields that are compared with or combined with numbers to DOUBLE.

        JSON fields are extracted as VARCHAR. DuckDB 0.10+ doesn't implicitly cast VARCHAR to numbers, so expressions
        such as `price > 5`, `price between 1 and 10`, `price * 2` and `sum(price)` raise a Binder Error, which also aborts
        the transaction. JSON fields are only cast when the other operand is a numeric literal or a numeric bind parameter.
        String comparisons are left as is. Values that aren't numbers cast to NULL, which doesn't match a numeric comparison.

        Args:
            clause: query clause text
            parameters: dict of named parameters to bind to placeholders

        Returns:
            clause with numeric JSON field expressions cast to DOUBLE
        """

        # Skip clauses without JSON fields
        if not clause or self.jsonprefix() not in clause:
            return clause

        def numeric(operand):
            # Bind parameters are numeric when the bound value is an int or float (bool is excluded)
            operand = operand.strip()
            if operand.startswith(":"):
                value = parameters.get(operand[1:]) if parameters else None
                return isinstance(value, (int, float)) and not isinstance(value, bool)

            return True

        field, number, operator, cast = DuckDB.JSON_FIELD, DuckDB.NUMBER, DuckDB.OPERATOR, DuckDB.NUMERIC_CAST

        # field <operator> number, i.e. price > 5, price * 2
        clause = re.sub(
            rf"({field})(\s*(?:{operator})\s*)({number})",
            lambda m: f"{cast.format(m.group(1))}{m.group(2)}{m.group(3)}" if numeric(m.group(3)) else m.group(0),
            clause,
        )

        # number <operator> field, i.e. 5 < price
        clause = re.sub(
            rf"({number})(\s*(?:{operator})\s*)({field})",
            lambda m: f"{m.group(1)}{m.group(2)}{cast.format(m.group(3))}" if numeric(m.group(1)) else m.group(0),
            clause,
        )

        # field [not] between number and number
        clause = re.sub(
            rf"({field})(\s+(?:not\s+)?between\s+)({number})(\s+and\s+)({number})",
            lambda m: (
                f"{cast.format(m.group(1))}{m.group(2)}{m.group(3)}{m.group(4)}{m.group(5)}"
                if numeric(m.group(3)) and numeric(m.group(5))
                else m.group(0)
            ),
            clause,
            flags=re.IGNORECASE,
        )

        # field [not] in (number, ...)
        clause = re.sub(
            rf"({field})(\s+(?:not\s+)?in\s*)\(([^()']*)\)",
            lambda m: (
                f"{cast.format(m.group(1))}{m.group(2)}({m.group(3)})"
                if all(re.fullmatch(number, x.strip()) and numeric(x) for x in m.group(3).split(","))
                else m.group(0)
            ),
            clause,
            flags=re.IGNORECASE,
        )

        # sum(field) and avg(field) require numbers
        clause = re.sub(
            rf"\b(sum|avg)(\(\s*(?:distinct\s+)?)({field})(\s*\))",
            lambda m: f"{m.group(1)}{m.group(2)}{cast.format(m.group(3))}{m.group(4)}",
            clause,
            flags=re.IGNORECASE,
        )

        return clause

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
