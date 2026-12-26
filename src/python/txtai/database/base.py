"""
Database module
"""

import logging
import re

from types import BuiltinFunctionType, FunctionType, MethodType

from .encoder import EncoderFactory
from .sql import SQL, SQLError, Token

# Logging configuration
logger = logging.getLogger(__name__)


class Database:
    """
    Base class for database instances. This class encapsulates a content database used for
    storing field content as dicts and objects. The database instance works in conjunction
    with a vector index to execute SQL-driven similarity search.
    """

    def __init__(self, config):
        """
        Creates a new Database.

        Args:
            config: database configuration
        """

        # Initialize configuration
        self.configure(config)

    def load(self, path):
        """
        Loads a database path.

        Args:
            path: database url
        """

        raise NotImplementedError

    def insert(self, documents, index=0):
        """
        Inserts documents into the database.

        Args:
            documents: list of documents to save
            index: indexid offset, used for internal ids
        """

        raise NotImplementedError

    def delete(self, ids):
        """
        Deletes documents from database.

        Args:
            ids: ids to delete
        """

        raise NotImplementedError

    def reindex(self, config):
        """
        Reindexes internal database content and streams results back. This method must renumber indexids
        sequentially as deletes could have caused indexid gaps.

        Args:
            config: new configuration
        """

        raise NotImplementedError

    def savepoint(self):
        """
        Creates a savepoint that rollback restores, if supported.

        Returns:
            True if a savepoint was created, False otherwise
        """

        return False

    def release(self):
        """
        Releases the last savepoint and keeps changes made since then.
        """

    def rollback(self):
        """
        Rolls back changes made since the last savepoint.
        """

    def save(self, path):
        """
        Saves a database at path.

        Args:
            path: path to write database
        """

        raise NotImplementedError

    def close(self):
        """
        Closes this database.
        """

        raise NotImplementedError

    def ids(self, ids):
        """
        Retrieves the internal indexids for a list of ids. Multiple indexids may be present for an id in cases
        where data is segmented.

        Args:
            ids: list of document ids

        Returns:
            list of (indexid, id)
        """

        raise NotImplementedError

    def count(self):
        """
        Retrieves the count of this database instance.

        Returns:
            total database count
        """

        raise NotImplementedError

    def search(self, query, similarity=None, limit=None, parameters=None, indexids=False):
        """
        Runs a search against the database. Supports the following methods:

            1. Standard similarity query. This mode retrieves content for the ids in the similarity results
            2. Similarity query as SQL. This mode will combine similarity results and database results into
               a single result set. Similarity queries are set via the SIMILAR() function.
            3. SQL with no similarity query. This mode runs a SQL query and retrieves the results without similarity queries.

        Example queries:
            "natural language processing" - standard similarity only query
            "select * from txtai where similar('natural language processing')" - similarity query as SQL
            "select * from txtai where similar('nlp') and entry > '2021-01-01'" - similarity query with additional SQL clauses
            "select id, text, score from txtai where similar('nlp')" - similarity query with additional SQL column selections
            "select * from txtai where entry > '2021-01-01' - database only query

        Args:
            query: input query
            similarity: similarity results as [(indexid, score)]
            limit: maximum number of results to return
            parameters: dict of named parameters to bind to placeholders

        Returns:
            query results as a list of dicts
            list of ([indexid, score]) if indexids is True
        """

        # Parse query if necessary
        if isinstance(query, str):
            query = self.parse(query)

        # Add in similar results
        where = query.get("where")

        if "select" in query and similarity:
            for x in range(len(similarity)):
                # Match the whole token, so that __SIMILAR__1 doesn't match the start of __SIMILAR__10
                token = re.compile(rf"{Token.SIMILAR_TOKEN}{x}(?!\d)")
                if where and token.search(where):
                    where = token.sub(self.embed(similarity, x), where)

        elif similarity:
            # Not a SQL query, load similarity results, if any
            where = self.embed(similarity, 0)

        # Save where
        query["where"] = where

        # Run query
        return self.query(query, limit, parameters, indexids)

    def parse(self, query):
        """
        Parses a query into query components.

        Args:
            query: input query

        Returns:
            dict of parsed query components
        """

        return self.sql(query)

    def resolve(self, name, alias=None):
        """
        Resolves a query column name with the database column name. This method also builds alias expressions
        if alias is set.

        Args:
            name: query column name
            alias: alias name, defaults to None

        Returns:
            database column name
        """

        raise NotImplementedError

    def embed(self, similarity, batch):
        """
        Embeds similarity query results into a database query.

        Args:
            similarity: similarity results as [(indexid, score)]
            batch: batch id
        """

        raise NotImplementedError

    def query(self, query, limit, parameters, indexids):
        """
        Executes query against database.

        Args:
            query: input query
            limit: maximum number of results to return
            parameters: dict of named parameters to bind to placeholders
            indexids: results are returned as [(indexid, score)] regardless of select clause parameters if True

        Returns:
            query results
        """

        raise NotImplementedError

    def configure(self, config):
        """
        Initialize configuration.

        Args:
            config: configuration
        """

        # Database configuration
        self.config = config

        # SQL parser
        self.sql = SQL(self)

        # Load objects encoder
        encoder = self.config.get("objects")
        self.encoder = EncoderFactory.create(encoder) if encoder else None

        # Columns configuration
        columns = config.get("columns", {})
        self.text = columns.get("text", "text")
        self.object = columns.get("object", "object")

        # JSON data storage. If not set, all columns are stored (default).
        # Otherwise, only columns stored in store list are kept.
        # If store is set to None, no columns are stored.
        self.store = ([] if columns["store"] is None else columns["store"]) if "store" in columns else None

        # Custom functions and expressions
        self.functions, self.expressions = None, None

        # Load custom functions
        self.registerfunctions(self.config)

        # Load custom expressions
        self.registerexpressions(self.config)

    def registerfunctions(self, config):
        """
        Register custom functions. This method stores the function details for underlying
        database implementations to handle.

        Args:
            config: database configuration
        """

        inputs = config.get("functions") if config else None
        if inputs:
            functions = []
            for fn in inputs:
                name, argcount, deterministic = None, -1, None

                # Optional function configuration
                if isinstance(fn, dict):
                    name, argcount, fn, deterministic = (fn.get("name"), fn.get("argcount", -1), fn["function"], fn.get("deterministic"))

                # Determine if this is a callable object or a function. Methods and builtins are named by their own name.
                if not isinstance(fn, (BuiltinFunctionType, FunctionType, MethodType)) and hasattr(fn, "__call__"):
                    name = name if name else fn.__class__.__name__.lower()
                    fn = fn.__call__
                else:
                    name = name if name else fn.__name__.lower()

                # Store function details
                functions.append((name, argcount, fn, deterministic))

            # pylint: disable=W0201
            self.functions = functions

    def registerexpressions(self, config):
        """
        Register custom expressions. This method parses and resolves expressions for later use in SQL queries.

        Args:
            config: database configuration
        """

        inputs = config.get("expressions") if config else None
        if inputs:
            expressions = {}
            for entry in inputs:
                name = entry.get("name")
                expression = entry.get("expression", name)
                if name:
                    expressions[name] = {"expression": self.sql.snippet(expression), "index": entry.get("index", False)}

            # pylint: disable=W0201
            self.expressions = expressions

    def execute(self, function, *args):
        """
        Executes a user query. This method has common error handling logic.

        Args:
            function: database execute function
            args: function arguments

        Returns:
            result of function(args)
        """

        try:
            # Debug log SQL
            logger.debug(" ".join(["%s"] * len(args)), *args)

            return function(*args)
        except Exception as e:
            raise SQLError(e) from None

    def setting(self, name, default=None):
        """
        Looks up database specific setting.

        Args:
            name: setting name
            default: default value when setting not found

        Returns:
            setting value
        """

        # Get the database-specific config object
        database = self.config.get(self.config["content"])

        # Get setting value, set default value if not found
        setting = database.get(name) if database else None
        return setting if setting else default
