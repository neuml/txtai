"""
Query module
"""

import logging
import re
from shlex import shlex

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

        # Parameters
        where, offset, nodes, similar = None, None, [], []

        # Tokenize query. Quoted text is a single token, so keywords within quotes are not read as clauses.
        tokens, positions = SQL().tokenize(query)
        keywords = [token.lower() for token in tokens]

        # Parse where clause
        if "where" in positions and "return" in keywords[positions["where"] :]:
            start = positions["where"] + 1
            where = " ".join(tokens[start : keywords.index("return", start)])

        # Parse limit clause
        limit = self.number(keywords, "limit")

        # Parse skip clause when results are ordered first by score desc. Graph results with no ORDER BY do not follow score order.
        if "order" in positions:
            start = positions["order"] + 2
            if " ".join(keywords[start : start + 2]).endswith(".score desc"):
                offset = self.number(keywords, "skip")

        # Parse similar clauses
        for x, match in enumerate(re.finditer(r"""similar\(((?:"[^"]*"|'[^']*'|[^)'"])+)\)""", query, flags=re.DOTALL | re.IGNORECASE)):
            # Replace similar clause with placeholder
            query = query.replace(match.group(0), f"{Query.SIMILAR}{x}")

            # Parse similar clause parameters, commas inside quotes are kept
            params = shlex(match.group(1), posix=True)
            params.whitespace, params.whitespace_split = ",", True
            params = [param.strip() for param in params]

            nodes.append(params[0])
            similar.append(params[1:])

        # Return parsed query
        return {
            "query": query,
            "where": where,
            "limit": limit,
            "offset": offset,
            "scoreorder": offset is not None,
            "nodes": nodes,
            "similar": similar,
        }

    def number(self, keywords, name):
        """
        Gets the number that follows a keyword.

        Args:
            keywords: lowercase query tokens
            name: keyword name

        Returns:
            number as a string or None if not found
        """

        return next((value for keyword, value in zip(keywords, keywords[1:]) if keyword == name and value.isdigit()), None)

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
