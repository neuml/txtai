"""
Query module
"""

import logging
import re

try:
    from grandcypher import GrandCypher

    GRANDCYPHER = True
except ImportError:
    GRANDCYPHER = False

from ..database.sql import SQL

# Logging configuration
logger = logging.getLogger(__name__)


class Query:
    """
    Runs openCypher graph queries using the GrandCypher library. This class also supports search functions.
    """

    # Similar token
    SIMILAR = "__SIMILAR__"

    # Query pattern
    QUERY = re.compile(r"\s*match\s+.+\breturn\s+", re.DOTALL | re.IGNORECASE)

    # Similar clause pattern
    CLAUSE = re.compile(r"""\bsimilar\s*\((?:"[^"]*"|'[^']*'|[^)'"])+\)""", re.DOTALL | re.IGNORECASE)

    def __init__(self):
        """
        Create a new graph query instance.
        """

        if not GRANDCYPHER:
            raise ImportError('GrandCypher is not available - install "graph" extra to enable')

    def __call__(self, graph, query, limit):
        """
        Runs a graph query.

        Args:
            graph: graph instance
            query: graph query, can be a full query string or a parsed query dictionary
            limit: number of results

        Returns:
            results
        """

        # Results by attribute and ids filter
        attributes, uids = None, None

        # Build the query from a parsed query
        if isinstance(query, dict):
            query, attributes, uids = self.build(query)

        # Filter graph, if applicable
        if uids:
            graph = self.filter(graph, attributes, uids)

        # Debug log graph query
        logger.debug(query)

        # Run openCypher query
        return GrandCypher(graph.backend, limit if limit is not None else 3).run(query)

    def isquery(self, queries):
        """
        Checks a list of queries to see if all queries are openCypher queries.

        Args:
            queries: list of queries to check

        Returns:
            True if all queries are openCypher queries
        """

        return all(isinstance(query, str) and Query.QUERY.match(query) for query in queries)

    def parse(self, query):
        """
        Parses a graph query. This method supports parsing search functions and replacing them with placeholders.

        Args:
            query: graph query

        Returns:
            parsed query as a dictionary
        """

        # Parse query clauses with the SQL parser. Quoted text is a single token, so keywords within quotes are not read as clauses.
        clauses = SQL()(f"SELECT id FROM txtai {query}")
        similar = clauses.get("similar", [])

        # Replace similar clauses with placeholders
        for x in range(len(similar)):
            query = Query.CLAUSE.sub(f"{Query.SIMILAR}{x}", query, count=1)

        # Parse skip when results are ordered first by score desc. Graph results with no ORDER BY do not follow score order.
        # SKIP isn't a SQL clause, the SQL parser leaves it at the end of the ORDER BY clause.
        skip = re.match(r"\w+\.score\s+desc\b.*\bskip\s+(\d+)", clauses["orderby"] or "", flags=re.DOTALL | re.IGNORECASE)

        # Return parsed query
        return {
            "query": query,
            "where": clauses["where"],
            "limit": clauses["limit"],
            "offset": skip.group(1) if skip else None,
            "scoreorder": skip is not None,
            "nodes": [params[0] for params in similar],
            "similar": [params[1:] for params in similar],
        }

    def build(self, parse):
        """
        Constructs a full query from a parsed query. This method supports substituting placeholders with search results.

        Args:
            parse: parsed query

        Returns:
            graph query
        """

        # Get query. Initialize attributes and uids.
        query, attributes, uids = parse["query"], {}, {}

        # Replace similar clause with id query
        if "results" in parse:
            for x, result in enumerate(parse["results"]):
                # Get query node
                node = parse["nodes"][x]

                # Add similar match attribute
                attribute = f"match_{x}"
                clause = f"{node}.{attribute} > 0"

                # Replace placeholder with search results, matching the whole placeholder so that
                # __SIMILAR__1 doesn't match the start of __SIMILAR__10
                query = re.sub(rf"{Query.SIMILAR}{x}(?!\d)", clause, query)

                # Add uids and scores
                for uid, score in result:
                    if uid not in uids:
                        uids[uid] = score

                # Add results by attribute matched
                attributes[attribute] = result

        # Return query, results by attribute matched and ids filter
        return query, attributes, uids.items()

    def filter(self, graph, attributes, uids):
        """
        Filters the input graph by uids. This method also adds similar match attributes.

        Args:
            graph: graph instance
            attributes: results by attribute matched
            uids: single list with all matching ids

        Returns:
            filtered graph
        """

        # Filter the graph
        graph = graph.filter(uids)

        # Add similar match attributes
        for attribute, result in attributes.items():
            for uid, score in result:
                graph.addattribute(uid, attribute, score)

        return graph
