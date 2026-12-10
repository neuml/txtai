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
        where, limit, offset, nodes, similar = None, None, None, [], []

        # Parse where clause
        match = re.search(r"where(.+?)return", query, flags=re.DOTALL | re.IGNORECASE)
        if match:
            where = match.group(1).strip()

        # Parse limit clause
        match = re.search(r"limit\s+(\d+)", query, flags=re.DOTALL | re.IGNORECASE)
        if match:
            limit = match.group(1)

        # Parse skip clause when results are ordered first by score desc. Graph results with no ORDER BY do not follow score order.
        # Most queries have no SKIP, so check for the keyword before the regex.
        if "skip" in query.lower():
            match = re.search(r"skip\s+(\d+)", query, flags=re.DOTALL | re.IGNORECASE)
            if match and re.search(r"order\s+by\s+\w+\.score\s+desc", query, flags=re.DOTALL | re.IGNORECASE):
                offset = match.group(1)

        # Find string literal ranges. Similar clauses inside literals are text, not function calls.
        quoted = []
        x = 0
        while x < len(query):
            if query[x] in ("'", '"'):
                start, quote = x, query[x]
                x += 1
                while x < len(query):
                    if query[x] == "\\":
                        x += 2
                        continue
                    if query[x] == quote:
                        x += 1
                        break
                    x += 1
                quoted.append((start, x))
            else:
                x += 1

        # Parse similar clauses that are not inside string literals
        matches = [
            match
            for match in re.finditer(r"""similar\(((?:"[^"]*"|'[^']*'|[^)'"])+)\)""", query, flags=re.DOTALL | re.IGNORECASE)
            if not any(start <= match.start() < end for start, end in quoted)
        ]

        for x, match in enumerate(matches):
            # Parse similar clause parameters, commas inside quotes are kept
            params = shlex(match.group(1), posix=True)
            params.whitespace, params.whitespace_split = ",", True
            params = [param.strip() for param in params]

            nodes.append(params[0])
            similar.append(params[1:])

        # Replace similar clauses with placeholders from the end to preserve match offsets
        for x in reversed(range(len(matches))):
            match = matches[x]
            query = query[: match.start()] + f"{Query.SIMILAR}{x}" + query[match.end() :]

        # Return parsed query
        return {
            "query": query,
            "where": where,
            "limit": limit,
            "offset": offset,
            "nodes": nodes,
            "similar": similar,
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
