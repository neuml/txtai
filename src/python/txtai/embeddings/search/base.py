"""
Search module
"""

import logging

from .errors import IndexNotFoundError
from .hybrid import Hybrid
from .scan import Scan

# Logging configuration
logger = logging.getLogger(__name__)


class Search:
    """
    Executes a batch search action. A search can be both index and/or database driven.
    """

    def __init__(self, embeddings, indexids=False, indexonly=False):
        """
        Creates a new search action.

        Args:
            embeddings: embeddings instance
            indexids: searches return indexids when True, otherwise run standard search
            indexonly: always runs an index search even when a database is available
        """

        self.embeddings = embeddings
        self.indexids = indexids or indexonly
        self.indexonly = indexonly

        # Alias embeddings attributes
        self.ann = embeddings.ann
        self.batchtransform = embeddings.batchtransform
        self.database = embeddings.database
        self.ids = embeddings.ids
        self.indexes = embeddings.indexes
        self.graph = embeddings.graph
        self.multivector = embeddings.multivector
        self.query = embeddings.query
        self.scoring = embeddings.scoring if embeddings.issparse() else None

    def __call__(self, queries, limit=None, weights=None, index=None, parameters=None):
        """
        Executes a batch search for queries. This method will run either an index search or an index + database search
        depending on if a database is available.

        Args:
            queries: list of queries
            limit: maximum results
            weights: hybrid score weights
            index: index name
            parameters: list of dicts of named parameters to bind to placeholders

        Returns:
            list of (id, score) per query for index search
            list of dict per query for an index + database search
            list of graph results for a graph index search
        """

        # Default input parameters
        limit = limit if limit is not None else 3
        weights = weights if weights is not None else 0.5

        # Return empty results if there is no database and indexes
        if not self.ann and not self.scoring and not self.multivector and not self.indexes and not self.database:
            return [[]] * len(queries)

        # Default index name if only subindexes set
        if not index and not self.ann and not self.scoring and not self.multivector and self.indexes:
            index = self.indexes.default()

        # Graph search
        if self.graph and self.graph.isquery(queries):
            return self.graphsearch(queries, limit, weights, index)

        # Database search
        if not self.indexonly and self.database:
            return self.dbsearch(queries, limit, weights, index, parameters)

        # Default vector index query (sparse, dense or hybrid)
        return self.search(queries, limit, weights, index)

    def search(self, queries, limit, weights, index):
        """
        Executes an index search. When only a sparse index is enabled, this is a a keyword search. When only
        a dense index is enabled, this is an ann search. When both are enabled, this is a hybrid search.
        When only the multi-vector component is enabled, this is an exact MaxSim search.

        This method will also query subindexes, if available.

        Args:
            queries: list of queries
            limit: maximum results
            weights: hybrid score weights, either one set of weights for all queries or a list of [dense, sparse] weights per query
            index: index name

        Returns:
            list of (id, score) per query
        """

        # Run against specified subindex
        if index:
            return self.subindex(queries, limit, weights, index)

        # Dissimilar queries are only supported with dense indexes
        if (self.scoring or not self.ann) and any(self.negate(query)[1] for query in queries):
            raise ValueError("Dissimilar queries are only supported with dense indexes")

        # Use stored multi-vectors only when no dense or sparse index is available
        if self.multivector and not self.ann and not self.scoring:
            results = self.multivector.batchsearch(queries, limit)
            return self.resolve([[(i, score) for i, score in result if score > 0] for result in results])

        # Run against base indexes
        hybrid = self.ann and self.scoring
        dense = self.dense(queries, limit * 10 if hybrid else limit) if self.ann else None
        sparse = self.sparse(queries, limit * 10 if hybrid else limit) if self.scoring else None

        # Combine scores together
        if hybrid:
            # Create weights array if single number passed
            if isinstance(weights, (int, float)):
                weights = [weights, 1 - weights]

            # Use the same weights for each query, unless a list of weights per query is passed
            if not isinstance(weights[0], (list, tuple)):
                weights = [weights] * len(queries)

            # Create weighted scores via hybrid fusion strategy
            fusion = Hybrid(self.scoring)
            return [fusion(vectors, weights[x], limit) for x, vectors in enumerate(zip(dense, sparse))]

        # Raise an error if when no indexes are available
        if not sparse and not dense:
            raise IndexNotFoundError("No indexes available")

        # Return single query results
        return dense if dense else sparse

    def subindex(self, queries, limit, weights, index):
        """
        Executes a subindex search.

        Args:
            queries: list of queries
            limit: maximum results
            weights: hybrid score weights
            index: index name

        Returns:
            list of (id, score) per query
        """

        # Check that index exists
        if not self.indexes or index not in self.indexes:
            raise IndexNotFoundError(f"Index '{index}' not found")

        # Run subindex search
        results = self.indexes[index].batchsearch(queries, limit, weights)
        return self.resolve(results)

    def dense(self, queries, limit):
        """
        Executes an dense vector search with an approximate nearest neighbor index. Queries that start
        with "-" run a dissimilar search with the negated query vector.

        Args:
            queries: list of queries
            limit: maximum results

        Returns:
            list of (id, score) per query
        """

        # Parse dissimilar queries
        queries = [self.negate(query) for query in queries]
        negate = [x for x, (_, dissimilar) in enumerate(queries) if dissimilar]

        # Convert queries to embedding vectors
        embeddings = self.batchtransform((None, query, None) for query, _ in queries)

        # Negate dissimilar query vectors
        if negate:
            if embeddings.dtype.kind == "u":
                raise ValueError("Dissimilar queries are not supported with quantized vectors")

            embeddings[negate] = -embeddings[negate]

        # Search approximate nearest neighbor index
        results = self.ann.search(embeddings, limit)

        # Remove deleted rows from dissimilar results
        for x in negate:
            results[x] = self.live(embeddings[[x]], results[x], limit)

        # Dissimilar scores are 1 - similarity
        results = [[(i, 1 + score) for i, score in r] if queries[x][1] else r for x, r in enumerate(results)]

        # Require scores to be greater than 0
        results = [[(i, score) for i, score in r if score > 0] for r in results]

        return self.resolve(results)

    def live(self, embeddings, results, limit):
        """
        Removes deleted rows from dissimilar results. Some backends keep deleted rows in the index with a score of 0,
        which ranks above all rows similar to the query when the query vector is negated.

        Args:
            embeddings: negated query vector
            results: dissimilar results for query vector
            limit: maximum results

        Returns:
            list of (id, score)
        """

        # Rows with a score of 0 are either deleted or unrelated to the query
        if all(score != 0 for _, score in results):
            return results

        # Search again with enough candidates to replace the deleted rows
        results = self.ann.search(embeddings, limit + self.ann.config["offset"] - self.ann.count())[0]

        # Keep rows that still have an id
        if self.database:
            return self.database.search("", [results], limit, indexids=True)

        return [(i, score) for i, score in results if self.ids[i] is not None][:limit]

    def negate(self, query):
        """
        Parses a leading "-" from a query. A backslash escapes the "-". Index-only searches (graph indexing)
        search the query as-is.

        Args:
            query: input query

        Returns:
            (query, True) for a dissimilar query, (query, False) otherwise
        """

        if isinstance(query, str) and not self.indexonly:
            if query.startswith("\\-"):
                return query[1:], False
            if len(query) > 1 and query[0] == "-" and not query[1].isspace():
                return query[1:], True

        return query, False

    def sparse(self, queries, limit):
        """
        Executes a sparse vector search with a sparse keyword or sparse vector index.

        Args:
            queries: list of queries
            limit: maximum results

        Returns:
            list of (id, score) per query
        """

        # Search sparse index
        results = self.scoring.batchsearch(queries, limit)

        # Require scores to be greater than 0
        results = [[(i, score) for i, score in r if score > 0] for r in results]

        return self.resolve(results)

    def resolve(self, results):
        """
        Resolves index ids. This is only executed when content is disabled.

        Args:
            results: results

        Returns:
            results with resolved ids
        """

        # Map indexids to ids if embeddings ids are available
        if not self.indexids and self.ids:
            return [[(self.ids[i], score) for i, score in r] for r in results]

        return results

    def dbsearch(self, queries, limit, weights, index, parameters):
        """
        Executes an index + database search.

        Args:
            queries: list of queries
            limit: maximum results
            weights: default hybrid score weights
            index: default index name
            parameters: list of dicts of named parameters to bind to placeholders

        Returns:
            list of dict per query
        """

        # Parse queries
        queries = self.parse(queries)

        # The largest query limit only sets the number of index candidates; each query keeps its own LIMIT or the limit parameter
        candidates = max(limit, self.limit(queries, parameters))

        # Bulk index scan. The database query skips OFFSET rows, so add them to the number of candidates.
        scan = Scan(self.search, candidates + self.offset(queries, parameters), weights, index)(queries, parameters)

        # Combine index search results with database search results
        results = []
        for x, query in enumerate(queries):
            # Run the database query, get matching bulk searches for current query
            result = self.database.search(
                query, [r for y, r in scan if x == y], limit, parameters[x] if parameters and parameters[x] else None, self.indexids
            )
            results.append(result)

        return results

    def parse(self, queries):
        """
        Parses a list of database queries.

        Args:
            queries: list of queries

        Returns:
            parsed queries
        """

        # Parsed queries
        parsed = []

        for query in queries:
            # Parse query
            parse = self.database.parse(query)

            # Transform query if SQL not parsed and reparse
            if self.query and "select" not in parse:
                # Generate query
                query = self.query(query)
                logger.debug(query)

                # Reparse query
                parse = self.database.parse(query)

            parsed.append(parse)

        return parsed

    def limit(self, queries, parameters=None):
        """
        Parses the largest LIMIT clause from queries.

        Args:
            queries: list of queries
            parameters: list of dicts of named parameters to bind to placeholders

        Returns:
            largest limit number or 0 if not found
        """

        # Override limit with largest limit from database queries
        qlimit = 0
        for x, query in enumerate(queries):
            l = self.number(query.get("limit"), parameters[x] if parameters else None)

            qlimit = l if l > qlimit else qlimit

        return qlimit

    def offset(self, queries, parameters=None):
        """
        Parses the largest OFFSET clause from queries ordered by score.

        Args:
            queries: list of queries
            parameters: list of dicts of named parameters to bind to placeholders

        Returns:
            largest offset number or 0 if not found
        """

        qoffset = 0
        for x, query in enumerate(queries):
            o = self.number(query.get("offset"), parameters[x] if parameters else None)

            # Only a query ordered first by score desc counts its offset. Any other order, or a select alias named score that replaces
            # the similarity score in the order, must see the same candidates on every page.
            if o > qoffset:
                orderby = query.get("orderby")
                if (not orderby or orderby.split(",")[0].strip().lower() == "score desc") and "score" not in query.get("aliases", {}):
                    qoffset = o

        return qoffset

    def number(self, value, parameters):
        """
        Parses a LIMIT or OFFSET value. A ":name" bind parameter resolves to its bound value.

        Args:
            value: clause value
            parameters: dict of named parameters to bind to placeholders

        Returns:
            value as an int or 0 if it isn't a non-negative integer
        """

        if isinstance(value, str) and value.startswith(":") and parameters:
            value = parameters.get(value[1:])

        value = str(value) if value is not None else ""
        return int(value) if value.isdigit() else 0

    def graphsearch(self, queries, limit, weights, index):
        """
        Executes an index + graph search.

        Args:
            queries: list of queries
            limit: maximum results
            weights: default hybrid score weights
            index: default index name

        Returns:
            graph search results
        """

        # Parse queries
        queries = [self.graph.parse(query) for query in queries]

        # Override limit with query limit, if applicable
        limit = max(limit, self.limit(queries))

        # Bulk index scan. The graph query drops SKIP rows, so add them to the number of candidates.
        # Graph nodes are keyed by index ids, so results must not be resolved to ids.
        search = Search(self.embeddings, indexids=True).search
        scan = Scan(search, limit + self.offset(queries), weights, index)(queries, None)

        # Combine index search results with database search results
        for x, query in enumerate(queries):
            # Add search results to query
            query["results"] = [r for y, r in scan if x == y]

        return self.graph.batchsearch(queries, limit, self.indexids)
