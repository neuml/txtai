"""
Scan module
"""


class Scan:
    """
    Scans indexes for query matches.
    """

    def __init__(self, search, limit, weights, index):
        """
        Creates a new scan instance.

        Args:
            search: index search function
            limit: maximum results
            weights: default hybrid score weights
            index: default index name
        """

        # Index search function
        self.search = search

        # Default query limit
        self.limit = limit

        # Default number of candidates
        self.candidates = None

        # Default query weights
        self.weights = weights

        # Default index
        self.index = index

    def __call__(self, queries, parameters):
        """
        Executes a scan for a list of queries.

        Args:
            queries: list of queries to run
            parameters: list of dicts of named parameters to bind to placeholders

        Returns:
            list of (id, score) per query
        """

        # Query results group by unique query clause id
        results = {}

        # Default number of candidates
        default = None

        # Group by index and run
        for index, iqueries in self.parse(queries, parameters).items():
            # Number of candidates per query. Queries without a candidates argument use the default.
            # An explicit nonpositive count is kept as 0 candidates rather than falling back to the default.
            if not default and any(query.candidates is None for query in iqueries):
                default = self.default(queries)

            candidates = [max(query.candidates, 0) if query.candidates is not None else default for query in iqueries]

            # Query weights to pass to batch search. Each query keeps its own weights, queries without weights use the default.
            weights = [query.weights if query.weights is not None else self.weights for query in iqueries]
            weights = [[weight, 1 - weight] if isinstance(weight, (int, float)) else weight for weight in weights]

            # Index to run query against
            index = index if index else self.index

            # Run index searches with the largest number of candidates. A nonpositive count for every
            # query in the group has no candidates to search for.
            if max(candidates) > 0:
                for x, result in enumerate(self.search([query.text for query in iqueries], max(candidates), weights, index)):
                    # Save query id and results to later join to original query. Each query keeps its own number of candidates.
                    results[iqueries[x].uid] = (iqueries[x].qid, result[: candidates[x]])
            else:
                for query in iqueries:
                    results[query.uid] = (query.qid, [])

        # Sort by query uid and return results
        return [result for _, result in sorted(results.items())]

    def parse(self, queries, parameters):
        """
        Parse index query clauses from a list of parsed queries.

        Args:
            queries: list of parsed queries
            parameters: list of dicts of named parameters to bind to placeholders

        Returns:
            index query clauses grouped by index
        """

        results, uid = {}, 0
        for x, query in enumerate(queries):
            if "similar" in query:
                # Extract similar query clauses
                for params in query["similar"]:
                    # Resolve bind parameters
                    if parameters and parameters[x]:
                        params = self.bind(params, parameters[x])

                    # Parse query clause
                    clause = Clause(uid, x, params)

                    # Create clause list for index
                    if clause.index not in results:
                        results[clause.index] = []

                    # Add query to index list, increment uid
                    results[clause.index].append(clause)
                    uid += 1

        return results

    def bind(self, similar, parameters):
        """
        Resolves bind parameters for a similar function call.

        Args:
            similar: similar function call arguments
            parameters: bind parameters

        Returns:
            similar function call arguments with resolved bind parameters
        """

        resolved = []
        for p in similar:
            # Resolve bind parameters
            if isinstance(p, str) and p.startswith(":") and p[1:] in parameters:
                resolved.append(parameters[p[1:]])
            else:
                resolved.append(p)

        return resolved

    def default(self, queries):
        """
        Derives the default number of candidates. The number of candidates are the number of results to bring back
        from index queries. This is an optional argument to similar() clauses.

        For a single query filter clause, the default is the query limit. With multiple filtering clauses, the default is
        10x the query limit. This ensures that limit results are still returned with additional filtering after an index query.

        Args:
            queries: list of queries

        Returns:
            default candidate list size
        """

        multitoken = any(query.get("where") and len(query["where"].split()) > 1 for query in queries)
        return self.limit * 10 if multitoken else self.limit


class Clause:
    """
    Parses and stores query clause parameters.
    """

    def __init__(self, uid, qid, params):
        """
        Creates a new query clause.

        Args:
            uid: query clause id
            qid: query id clause is a part of
            params: query parameters to parse
        """

        self.uid, self.qid = uid, qid
        self.text, self.index = params[0], None
        self.candidates, self.weights = None, None

        # Parse additional similar clause parameters
        if len(params) > 1:
            self.parse(params[1:])

    def parse(self, params):
        """
        Parses clause parameters into this instance.

        Args:
            params: query clause parameters
        """

        # SQL tokenization splits a negative literal into a separate "-" token. Rejoin it with the
        # number that follows so it parses as a signed value instead of an index named "-".
        merged = []
        for param in params:
            if merged and merged[-1] == "-" and isinstance(param, str) and param.replace(".", "", 1).isdigit():
                merged[-1] += param
            else:
                merged.append(param)

        for param in merged:
            if (isinstance(param, str) and param.removeprefix("-").isdigit()) or isinstance(param, int):
                # Number of query candidates. A negative count is a candidate count, not an index name.
                self.candidates = int(param)

            elif (isinstance(param, str) and param.replace(".", "", 1).isdigit()) or isinstance(param, float):
                # Hybrid score weights
                self.weights = float(param)

            else:
                # Target index
                self.index = param
