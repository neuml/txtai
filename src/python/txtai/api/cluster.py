"""
Cluster module
"""

import asyncio
import json
import random
import urllib.parse
import zlib

# Conditional import
try:
    import aiohttp

    AIOHTTP = True
except ImportError:
    AIOHTTP = False

from ..database.sql import Aggregate, SQL


class Cluster:
    """
    Aggregates multiple embeddings shards into a single logical embeddings instance.
    """

    # pylint: disable=W0231
    def __init__(self, config=None):
        """
        Creates a new Cluster.

        Args:
            config: cluster configuration
        """

        if not AIOHTTP:
            raise ImportError('Clustering is not available - install "api-cluster" extra to enable')

        # Configuration
        self.config = config

        # Embeddings shard urls
        self.shards = None
        if "shards" in self.config:
            self.shards = self.config["shards"]

        # Query aggregator
        self.aggregate = Aggregate()

    def search(self, query, limit=None, weights=None, index=None, parameters=None, graph=False):
        """
        Finds documents most similar to the input query. This method will run either an index search
        or an index + database search depending on if a database is available.

        Args:
            query: input query
            limit: maximum results
            weights: hybrid score weights, if applicable
            index: index name, if applicable
            parameters: dict of named parameters to bind to placeholders
            graph: return graph results if True

        Returns:
            list of {id: value, score: value} for index search, list of dict for an index + database search
        """

        # Shards run the query without OFFSET, which is applied to the merged results
        shardquery, window = self.window(query, limit, parameters)

        # Build URL
        params = {"query": shardquery}
        if limit is not None:
            params["limit"] = limit
        if weights is not None:
            params["weights"] = weights
        if index:
            params["index"] = index
        if parameters:
            params["parameters"] = json.dumps(parameters) if isinstance(parameters, dict) else parameters
        if graph is not None:
            params["graph"] = graph

        action = f"search?{urllib.parse.urlencode(params)}"

        # Run query and flatten results into single results list
        results = []
        for result in self.execute("get", action):
            results.extend(result)

        # Combine aggregate functions and sort
        results = self.aggregate(query, results)

        # Limit results
        return results[window]

    def batchsearch(self, queries, limit=None, weights=None, index=None, parameters=None, graph=False):
        """
        Finds documents most similar to the input queries. This method will run either an index search
        or an index + database search depending on if a database is available.

        Args:
            queries: input queries
            limit: maximum results
            weights: hybrid score weights, if applicable
            index: index name, if applicable
            parameters: list of dicts of named parameters to bind to placeholders
            graph: return graph results if True

        Returns:
            list of {id: value, score: value} per query for index search, list of dict per query for an index + database search
        """

        # Shards run each query without OFFSET, which is applied to the merged results
        windows = [self.window(query, limit, parameters[x] if parameters else None) for x, query in enumerate(queries)]

        # POST parameters
        params = {"queries": [shardquery for shardquery, _ in windows]}
        if limit is not None:
            params["limit"] = limit
        if weights is not None:
            params["weights"] = weights
        if index:
            params["index"] = index
        if parameters:
            params["parameters"] = parameters
        if graph is not None:
            params["graph"] = graph

        # Run query
        batch = self.execute("post", "batchsearch", [params] * len(self.shards))

        # Combine results per query
        results = []
        for x, query in enumerate(queries):
            result = []
            for section in batch:
                result.extend(section[x])

            # Aggregate, sort and limit results
            results.append(self.aggregate(query, result)[windows[x][1]])

        return results

    def window(self, query, limit, parameters=None):
        """
        Gets the query to run on each shard and the slice of merged results to return. A SQL LIMIT clause takes precedence
        over the limit parameter, same as a single shard. ":name" LIMIT and OFFSET values resolve to their bound values.
        Shards only hold part of the data, so they skip no rows and the OFFSET is applied to the merged results.

        Args:
            query: input query
            limit: maximum results
            parameters: dict of named parameters to bind to placeholders

        Returns:
            (shard query, results slice)
        """

        sql = SQL()
        clauses = sql(query)
        qlimit, offset = [
            str(parameters.get(value[1:], "")) if value and value.startswith(":") and isinstance(parameters, dict) else value
            for value in (clauses.get("limit"), clauses.get("offset"))
        ]

        # A SQL LIMIT clause takes precedence over the request limit, same as a single shard
        limit = int(qlimit) if qlimit and qlimit.isdigit() else (limit if limit is not None else 10)

        # Return between 1 and 250 results, defaults to 10
        limit = max(1, min(250, int(limit)))

        # Shards return the first OFFSET + LIMIT rows
        offset = int(offset) if offset and offset.isdigit() else 0
        if offset:
            tokens, positions = sql.tokenize(query.strip().rstrip(";"))
            query = f"{' '.join(tokens[:positions.get('limit', positions['offset'])])} limit {offset + limit}"

        return query, slice(offset, offset + limit)

    def add(self, documents):
        """
        Adds a batch of documents for indexing.

        Args:
            documents: list of {id: value, text: value}
        """

        self.execute("post", "add", self.shard(documents))

    def index(self):
        """
        Builds an embeddings index for previously batched documents.
        """

        self.execute("get", "index")

    def upsert(self):
        """
        Runs an embeddings upsert operation for previously batched documents.
        """

        self.execute("get", "upsert")

    def delete(self, ids):
        """
        Deletes from an embeddings cluster. Returns list of ids deleted.

        Args:
            ids: list of ids to delete

        Returns:
            ids deleted
        """

        return [uid for ids in self.execute("post", "delete", [ids] * len(self.shards)) for uid in ids]

    def reindex(self, config, function=None):
        """
        Recreates this embeddings index using config. This method only works if document content storage is enabled.

        Args:
            config: new config
            function: optional function to prepare content for indexing
        """

        self.execute("post", "reindex", [{"config": config, "function": function}] * len(self.shards))

    def count(self):
        """
        Total number of elements in this embeddings cluster.

        Returns:
            number of elements in embeddings cluster
        """

        return sum(self.execute("get", "count"))

    def shard(self, documents):
        """
        Splits documents into equal sized shards.

        Args:
            documents: input documents

        Returns:
            list of evenly sized shards with the last shard having the remaining elements
        """

        shards = [[] for _ in range(len(self.shards))]
        for document in documents:
            uid = document.get("id") if isinstance(document, dict) else document
            if isinstance(uid, str):
                # Quick int hash of string to help derive shard id (handles empty strings too)
                uid = zlib.adler32(uid.encode("utf-8"))
            elif not isinstance(uid, int):
                # Get random shard id when uid isn't a usable int (None, a tuple document, etc.)
                uid = random.randint(0, len(shards) - 1)

            shards[uid % len(self.shards)].append(document)

        return shards

    def execute(self, method, action, data=None):
        """
        Executes a HTTP action asynchronously.

        Args:
            method: get or post
            action: url action to perform
            data: post parameters

        Returns:
            json results if any
        """

        # Get urls
        urls = [f"{shard}/{action}" for shard in self.shards]
        close = False

        # Use existing loop if available, otherwise create one
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            close = True

        try:
            return loop.run_until_complete(self.run(urls, method, data))
        finally:
            # Close loop if it was created in this method
            if close:
                loop.close()

    async def run(self, urls, method, data):
        """
        Runs an async action.

        Args:
            urls: run against this list of urls
            method: get or post
            data: list of data for each url or None

        Returns:
            json results if any
        """

        async with aiohttp.ClientSession(raise_for_status=True) as session:
            tasks = []

            for x, url in enumerate(urls):
                if method == "post":
                    if not data or data[x]:
                        tasks.append(asyncio.ensure_future(self.post(session, url, data[x] if data else None)))
                else:
                    tasks.append(asyncio.ensure_future(self.get(session, url)))

            return await asyncio.gather(*tasks)

    async def get(self, session, url):
        """
        Runs an async HTTP GET request.

        Args:
            session: ClientSession
            url: url

        Returns:
            json results if any
        """

        async with session.get(url) as resp:
            return await resp.json()

    async def post(self, session, url, data):
        """
        Runs an async HTTP POST request.

        Args:
            session: ClientSession
            url: url
            data: data to POST

        Returns:
            json results if any
        """

        async with session.post(url, json=data) as resp:
            return await resp.json()
