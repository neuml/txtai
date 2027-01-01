"""
RDBMS module
"""

import json
import os

# Conditional import
try:
    from grand import Graph
    from grand.backends import SQLBackend, InMemoryCachedBackend

    from sqlalchemy import create_engine, text, StaticPool
    from sqlalchemy.schema import CreateSchema

    ORM = True
except ImportError:
    ORM = False

from .networkx import NetworkX


class RDBMS(NetworkX):
    """
    Graph instance backed by a relational database.
    """

    def __init__(self, config):
        # Check before super() in case those required libraries are also not available
        if not ORM:
            raise ImportError('RDBMS is not available - install "graph" extra to enable')

        super().__init__(config)

        # Graph and database instances
        self.graph = None
        self.database = None

    def __del__(self):
        if hasattr(self, "database") and self.database:
            self.database.close()

    def create(self):
        # Create graph instance
        self.graph, self.database = self.connect()

        # Clear previous graph, if available
        for table in [self.config.get("nodes", "nodes"), self.config.get("edges", "edges"), self.createmetadata()]:
            self.database.execute(text(f"DELETE FROM {table}"))

        # Return NetworkX compatible backend
        return self.graph.nx

    def scan(self, attribute=None, data=False):
        if attribute:
            for node in self.backend:
                attributes = self.node(node)
                if attribute in attributes:
                    yield (node, attributes) if data else node
        else:
            yield from super().scan(attribute, data)

    def addattribute(self, node, field, value):
        if self.hasnode(node):
            self.graph.backend.add_node(node, {field: value})

    def removeattribute(self, node, field):
        attributes = dict(self.node(node)) if self.hasnode(node) else {}
        if field not in attributes:
            return None

        value = attributes.pop(field)

        # Replace the stored attributes, add_node only merges them. Then clear cached reads.
        # pylint: disable=W0212
        self.graph.backend.backend._upsert_node(node, attributes)
        self.graph.backend.clear_cache()

        return value

    def load(self, path):
        # pylint: disable=W0613
        # Create graph instance
        self.graph, self.database = self.connect()

        # Store NetworkX compatible backend
        self.backend = self.graph.nx

        # Load topics and categories from the database, if previously saved.
        # The path argument is not used - graph data lives in the database.
        rows = self.database.execute(text(f"SELECT name, value FROM {self.createmetadata()}")).fetchall()
        data = {name: json.loads(value) if isinstance(value, str) else value for name, value in rows}
        self.categories = data.get("categories")
        self.topics = data.get("topics")

    def save(self, path):
        # pylint: disable=W0613
        # Persist topics and categories in the same database as the nodes and
        # edges. The path argument is not used - graph data lives in the database.
        table = self.createmetadata()
        self.database.execute(text(f"DELETE FROM {table}"))
        for name, value in [("categories", self.categories), ("topics", self.topics)]:
            self.database.execute(text(f"INSERT INTO {table} (name, value) VALUES (:name, :value)"), {"name": name, "value": json.dumps(value)})

        self.database.commit()

    def createmetadata(self):
        """
        Creates the table used to store graph metadata (topics and categories), if necessary.

        Returns:
            metadata table name
        """

        table = self.config.get("metadata", "metadata")

        # Schema mirrors the grand node/edge tables: String(64) primary key
        # and a JSON metadata column
        self.database.execute(text(f"CREATE TABLE IF NOT EXISTS {table} (name VARCHAR(64) PRIMARY KEY, value JSON)"))

        return table

    def close(self):
        # Parent logic
        super().close()

        # Close database connection
        self.database.close()

    def addedge(self, source, target, **attrs):
        # Store each undirected edge once in a canonical orientation so
        # (source, target) and (target, source) share one database row.
        source, target = self.canonical(source, target)
        super().addedge(source, target, **attrs)

    def addedges(self, edges):
        # Canonicalize orientation, then drop in-batch duplicates (last write
        # wins, like NetworkX) before the bulk insert.
        canonical = {}
        for edge in edges:
            source, target = edge[0], edge[1]
            attrs = edge[2] if len(edge) > 2 else {}
            source, target = self.canonical(source, target)
            canonical[(str(source), str(target))] = (source, target, attrs)

        if canonical:
            # Add edges in bulk (same as NetworkX.addedges)
            self.backend.add_edges_from(list(canonical.values()))

    def canonical(self, source, target):
        """
        Gets the canonical orientation for an edge.

        Args:
            source: source node id
            target: target node id

        Returns:
            (source, target) in canonical orientation
        """

        # Undirected edges have no direction - store each pair once in a
        # canonical orientation so (u, v) and (v, u) share one database row
        # and edge counts match NetworkX.
        if not self.backend.is_directed() and str(source) > str(target):
            return target, source
        return source, target

    def filter(self, nodes, graph=None):
        return super().filter(nodes, graph if graph else NetworkX(self.config))

    def connect(self):
        """
        Connects to a graph backed by a relational database.

        Args:
            Graph database instance
        """

        # Keyword arguments for SQLAlchemy
        kwargs = {"poolclass": StaticPool, "echo": False}
        url = self.config.get("url", os.environ.get("GRAPH_URL"))

        # Set default schema, if necessary
        schema = self.config.get("schema")
        if schema:
            # Check that schema exists
            engine = create_engine(url)
            with engine.begin() as connection:
                connection.execute(CreateSchema(schema, if_not_exists=True) if "postgresql" in url else text("SELECT 1"))

            # Set default schema
            kwargs["connect_args"] = {"options": f'-c search_path="{schema}"'} if "postgresql" in url else {}

        backend = SQLBackend(
            db_url=url,
            node_table_name=self.config.get("nodes", "nodes"),
            edge_table_name=self.config.get("edges", "edges"),
            sqlalchemy_kwargs=kwargs,
        )

        # pylint: disable=W0212
        return Graph(backend=InMemoryCachedBackend(backend, maxsize=None)), backend._connection
