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
    FAILURE = "This error aborted the DuckDB transaction. Unsaved changes are lost and the transaction has been rolled back."

    def __init__(self, config):
        super().__init__(config)

        if not DUCKDB:
            raise ImportError('DuckDB is not available - install "database" extra to enable')

    def save(self, path):
        # Use current path if both are the same file, i.e. a relative and an absolute path
        if self.path and os.path.exists(self.path) and os.path.exists(path) and os.path.samefile(self.path, path):
            path = self.path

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
        shared = self.isopen(path)
        if os.path.exists(path) and not shared:
            os.remove(path)

        # Create database connection
        # pylint: disable=I1101
        connection = duckdb.connect(path)

        # List of tables
        tables = ["documents", "objects", "sections"]

        # Replace the tables of an open database
        if shared:
            connection.begin()
            for table in tables:
                connection.execute(f"DROP TABLE IF EXISTS {table}")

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
            connection.execute("COMMIT" if shared else "CHECKPOINT")

        # Enable implicit string-to-number casting and start transaction
        connection.execute("SET old_implicit_casting = true")
        connection.begin()

        return connection

    def isopen(self, path):
        """
        Checks if a database file is open in this process. DuckDB connections share a database per path, connecting to path returns
        the open database, even after the file is deleted.

        Args:
            path: path to database file

        Returns:
            True if path is open, False otherwise
        """

        try:
            # Fails with this error if there is another connection that can write to path
            # pylint: disable=I1101
            duckdb.connect(path, read_only=True).close()
        except duckdb.ConnectionException:
            return True
        except duckdb.Error:
            # File doesn't exist or isn't a readable database
            pass

        return False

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
            #   - Skip quoted literals, quoted identifiers and :: type casts
            #   - Match on a word boundary, bind parameters can be followed by any non-word character, i.e. `in (:x)`
            params = []
            if parameters:
                keys = "|".join(re.escape(key) for key in sorted(parameters, key=len, reverse=True))
                pattern = rf"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|::|:({keys})\b"
                params = [parameters[m.group(1)] for m in re.finditer(pattern, query) if m.group(1) is not None]
                query = re.sub(pattern, lambda m: "?" if m.group(1) is not None else m.group(0), query)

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
