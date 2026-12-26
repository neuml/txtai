"""
SQLite module
"""

import os
import re
import sqlite3

from .embedded import Embedded


class SQLite(Embedded):
    """
    Database instance backed by SQLite.
    """

    def connect(self, path=""):
        # Create connection
        connection = sqlite3.connect(path, check_same_thread=False)

        # Enable WAL mode, if necessary
        if self.setting("wal"):
            connection.execute("PRAGMA journal_mode=WAL")

        return connection

    def getcursor(self):
        return self.connection.cursor()

    def rows(self):
        return self.cursor

    def addfunctions(self):
        if self.connection:
            if not any(name.lower() == "regexp" for name, _, _, _ in self.functions or []):
                self.connection.create_function("regexp", 2, self.regexp)

        if self.connection and self.functions:
            # Enable callback tracebacks to show user-defined function errors
            sqlite3.enable_callback_tracebacks(True)

            # Create database functions
            for name, argcount, fn, deterministic in self.functions:
                self.connection.create_function(name, argcount, fn, deterministic=deterministic if deterministic is not None else False)

    def savepoint(self):
        # Initialize connection if not open
        self.initialize()

        # Releasing a savepoint created outside of a transaction commits it
        if not self.connection.in_transaction:
            self.cursor.execute("BEGIN")

        self.cursor.execute("SAVEPOINT txtai")
        return True

    def release(self):
        self.cursor.execute("RELEASE txtai")

    def rollback(self):
        self.cursor.execute("ROLLBACK TO txtai")
        self.release()

    def copy(self, path):
        # Delete existing file, if necessary
        if os.path.exists(path):
            os.remove(path)

        # Create database. Thread locking must be handled externally.
        connection = self.connect(path)

        if self.connection.in_transaction:
            # The backup call will hang if there are uncommitted changes, need to copy over
            # with iterdump (which is much slower)
            for sql in self.connection.iterdump():
                connection.execute(sql)
        else:
            # Database is up to date, can do a more efficient copy with SQLite C API
            self.connection.backup(connection)

        return connection

    def regexp(self, pattern, value):
        """
        Match a SQLite REGEXP pattern against a non-null value.

        Args:
            pattern: regex pattern
            value: value to search

        Returns:
            True if pattern matches, False otherwise
        """

        if pattern is None or value is None:
            return False

        # SQLite passes INTEGER and REAL values as numbers and BLOB values as bytes. Match against their text form.
        pattern, value = [x.decode("utf-8", errors="replace") if isinstance(x, bytes) else str(x) for x in (pattern, value)]

        return re.search(pattern, value) is not None
