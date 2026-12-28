"""
Client module
"""

import os
import re
import time

# Conditional import
try:
    from sqlalchemy import StaticPool, create_engine, insert, text as textsql
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.orm import Session, aliased
    from sqlalchemy.schema import CreateSchema

    from .schema import Base, Batch, Document, Object, Section, SectionBase, Score

    ORM = True
except ImportError:
    ORM = False

from .rdbms import RDBMS


class Client(RDBMS):
    """
    Database client instance. This class connects to an external database using SQLAlchemy. It supports any database
    that is supported by SQLAlchemy (PostgreSQL, MariaDB, etc) and has JSON support.
    """

    def __init__(self, config):
        """
        Creates a new Database.

        Args:
            config: database configuration parameters
        """

        # JSON column prefix, set to the SQL generated for the database dialect when connected
        self.prefix = "cast("

        super().__init__(config)

        if not ORM:
            raise ImportError('SQLAlchemy is not available - install "database" extra to enable')

        # SQLAlchemy parameters
        self.engine, self.dbconnection = None, None

    def insert(self, documents, index=0):
        # Initialize connection if not open
        self.initialize()

        # Wrap as a savepoint
        savepoint = self.connection.begin_nested()
        super().insert(documents, index)

        # Release savepoint, finalize rolls it back when the batch has duplicate ids
        if savepoint.is_active:
            savepoint.commit()

    def save(self, path):
        # Commit session and database connection
        super().save(path)

        if self.dbconnection:
            self.dbconnection.commit()

    def close(self):
        super().close()

        # Dispose of engine, which also closes dbconnection
        if self.engine:
            self.engine.dispose()

    def reindexstart(self):
        # Working table name
        name = f"rebuild{round(time.time() * 1000)}"

        # Create working table metadata
        type("Rebuild", (SectionBase,), {"__tablename__": name})
        Base.metadata.tables[name].create(self.dbconnection)

        return name

    def reindexend(self, name):
        # Remove table object from metadata
        Base.metadata.remove(Base.metadata.tables[name])

    def jsonprefix(self):
        # JSON column prefix
        return self.prefix

    def jsoncolumn(self, name):
        # Alias documents table
        d = aliased(Document, name="d")

        # Support both single keys ('status') and nested paths ('user.status')
        keys = name.split(".")
        target = tuple(keys) if len(keys) > 1 else keys[0]

        # Build JSON column expression for column
        return str(d.data[target].as_string().compile(dialect=self.engine.dialect, compile_kwargs={"literal_binds": True}))

    def createtables(self):
        # Create tables
        Base.metadata.create_all(self.dbconnection, checkfirst=True)

        # Clear existing data - table schema is created upon connecting to database
        for table in ["sections", "documents", "objects"]:
            self.cursor.execute(f"DELETE FROM {table}")

    def finalize(self):
        # Flush cached objects
        pending = list(self.connection.new)
        try:
            self.connection.flush()
        except IntegrityError:
            # Roll back this batch only, then replace stored rows. Keep the last document and object for each id.
            self.connection.get_nested_transaction().rollback()
            rows = {}
            for obj in pending:
                if isinstance(obj, (Document, Object)):
                    rows[(type(obj), obj.id)] = obj
                else:
                    self.connection.add(obj)

            for obj in rows.values():
                self.connection.merge(obj)

            self.connection.flush()

    def insertdocument(self, uid, data, tags, entry):
        self.connection.add(Document(id=uid, data=data, tags=tags, entry=entry))

    def insertobject(self, uid, data, tags, entry):
        self.connection.add(Object(id=uid, object=data, tags=tags, entry=entry))

    def insertsection(self, index, uid, text, tags, entry):
        # Save text section
        self.connection.add(Section(indexid=index, id=uid, text=text, tags=tags, entry=entry))

    def createbatch(self):
        # Create temporary batch table, if necessary
        Base.metadata.tables["batch"].create(self.dbconnection, checkfirst=True)

    def insertbatch(self, indexids, ids, batch):
        if indexids:
            self.connection.execute(insert(Batch), [{"indexid": i, "batch": batch} for i in indexids])
        if ids:
            self.connection.execute(insert(Batch), [{"id": str(uid), "batch": batch} for uid in ids])

    def createscores(self):
        # Create temporary scores table, if necessary
        Base.metadata.tables["scores"].create(self.dbconnection, checkfirst=True)

    def insertscores(self, scores):
        # Average scores by id
        if scores:
            self.connection.execute(insert(Score), [{"indexid": i, "score": sum(s) / len(s)} for i, s in scores.items()])

    def connect(self, path=None):
        # Connection URL
        content = self.config.get("content")

        # Read ENV variable, if necessary
        content = os.environ.get("CLIENT_URL") if content == "client" else content

        # Create engine using database URL
        self.engine = create_engine(content, poolclass=StaticPool, echo=False, json_serializer=lambda x: x)
        self.dbconnection = self.engine.connect()

        # JSON column prefix, the generated SQL up to the data column. For example, CAST(JSON_EXTRACT(d.data with SQLite.
        # Used to skip columns that are already resolved. Stopping at d.data keeps it from matching casts in user queries.
        self.prefix = self.jsoncolumn("data").partition("d.data")[0] + "d.data"

        # Create database session
        database = Session(self.dbconnection, autoflush=False)

        # Set default schema, if necessary
        schema = self.config.get("schema")
        if schema:
            with self.engine.begin():
                self.sqldialect(database, CreateSchema(schema, if_not_exists=True))

            self.sqldialect(database, textsql("SET search_path TO :schema"), {"schema": schema})

        return database

    def getcursor(self):
        return Cursor(self.connection)

    def rows(self):
        return self.cursor

    def addfunctions(self):
        return

    def sqldialect(self, database, sql, parameters=None):
        """
        Executes a SQL statement based on the current SQL dialect.

        Args:
            database: current database
            sql: SQL to execute
            parameters: optional bind parameters
        """

        args = (sql, parameters) if self.engine.dialect.name == "postgresql" else (textsql("SELECT 1"),)
        database.execute(*args)


class Cursor:
    """
    Implements basic compatibility with the Python DB-API.
    """

    # Quoted strings and identifiers. Matches [...] first, a quote within brackets doesn't open a string.
    QUOTED = re.compile(r"\[.*?\]|(['\"`]).*?\1", re.DOTALL)

    def __init__(self, connection):
        self.connection = connection
        self.result = None

    def __iter__(self):
        return self.result

    def execute(self, statement, parameters=None):
        """
        Executes statement.

        Args:
            statement: statement to execute
            parameters: optional dictionary with bind parameters
        """

        if isinstance(statement, str):
            # Escape colons within quotes, SQLAlchemy otherwise reads text such as '/users/:id' as having a bind parameter
            statement = textsql(Cursor.QUOTED.sub(lambda x: x[0].replace(":", "\\:") if x[1] else x[0], statement))

        self.result = self.connection.execute(statement, parameters)

    def fetchall(self):
        """
        Fetches all rows from the current result.

        Returns:
            all rows from current result
        """

        return self.result.all() if self.result else None

    def fetchone(self):
        """
        Fetches first row from current result.

        Returns:
            first row from current result
        """

        return self.result.first() if self.result else None

    @property
    def description(self):
        """
        Returns columns for current result.

        Returns:
            list of columns
        """

        return [(key,) for key in self.result.keys()] if self.result else None
