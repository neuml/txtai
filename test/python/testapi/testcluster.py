"""
Cluster API module tests
"""

import json
import os
import tempfile
import unittest
import urllib.parse

from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Thread
from unittest.mock import patch

from fastapi.testclient import TestClient

from txtai.api import application, Cluster
from txtai.database import SQL


# Configuration for an embeddings cluster
CLUSTER = """
cluster:
    shards:
        - http://127.0.0.1:8002
        - http://127.0.0.1:8003
"""


class RequestHandler(BaseHTTPRequestHandler):
    """
    Test HTTP handler.
    """

    def do_GET(self):
        """
        GET request handler.
        """

        self.server.requests.append(self.path)

        if self.path == "/count":
            response = 26
        elif self.path.startswith("/search?query=select"):
            if "group+by+id" in self.path:
                response = [{"count(*)": 26}]
            elif "group+by+text" in self.path:
                response = [{"count(*)": 12, "text": "This is a test"}, {"count(*)": 14, "text": "And another test"}]
            elif "group+by+txt" in self.path:
                response = [{"count(*)": 12, "txt": "This is a test"}, {"count(*)": 14, "txt": "And another test"}]
            else:
                if self.server.server_port == 8002:
                    response = [{"count(*)": 12, "count(indexid)": 12, "min(indexid)": 0, "max(indexid)": 11, "avg(indexid)": 6.3}]
                else:
                    response = [{"count(*)": 16, "count(indexid)": 16, "min(indexid)": 2, "max(indexid)": 14, "avg(indexid)": 6.7}]
        elif self.path.startswith("/search"):
            response = [{"id": 4, "score": 0.40}]
        else:
            response = {"result": "ok"}

        # Convert response to string
        response = json.dumps(response).encode("utf-8")

        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", len(response))
        self.end_headers()

        self.wfile.write(response)
        self.wfile.flush()

    def do_POST(self):
        """
        POST request handler.
        """

        length = int(self.headers.get("content-length", 0))
        self.server.requests.append((self.path, json.loads(self.rfile.read(length)) if length else None))

        if self.path.startswith("/batchsearch"):
            response = [[{"id": 4, "score": 0.40}], [{"id": 1, "score": 0.40}]]
        elif self.path.startswith("/delete"):
            if self.server.server_port == 8002:
                response = [0]
            else:
                response = []
        else:
            response = {"result": "ok"}

        response = json.dumps(response).encode("utf-8")

        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", len(response))
        self.end_headers()

        self.wfile.write(response)
        self.wfile.flush()


@unittest.skipIf(os.name == "nt", "TestCluster skipped on Windows")
class TestCluster(unittest.TestCase):
    """
    API tests for embeddings clusters
    """

    @staticmethod
    @patch.dict(os.environ, {"CONFIG": os.path.join(tempfile.gettempdir(), "testapi.yml"), "API_CLASS": "txtai.api.API"})
    def start():
        """
        Starts a mock FastAPI client.
        """

        config = os.path.join(tempfile.gettempdir(), "testapi.yml")

        with open(config, "w", encoding="utf-8") as output:
            output.write(CLUSTER)

        # Create new application and set on client
        application.app = application.create()
        client = TestClient(application.app)
        application.start()

        return client

    @classmethod
    def setUpClass(cls):
        """
        Create API client on creation of class.
        """

        cls.client = TestCluster.start()

        cls.httpd1 = HTTPServer(("127.0.0.1", 8002), RequestHandler)
        cls.httpd1.requests = []

        server1 = Thread(target=cls.httpd1.serve_forever, daemon=True)
        server1.start()

        cls.httpd2 = HTTPServer(("127.0.0.1", 8003), RequestHandler)
        cls.httpd2.requests = []

        server2 = Thread(target=cls.httpd2.serve_forever, daemon=True)
        server2.start()

        # Index data
        cls.client.post("add", json=[{"id": 0, "text": "test"}])
        cls.client.get("index")

    @classmethod
    def tearDownClass(cls):
        """
        Shutdown mock http server.
        """

        cls.httpd1.shutdown()
        cls.httpd2.shutdown()

    def testCount(self):
        """
        Test cluster count
        """

        self.assertEqual(self.client.get("count").json(), 52)

    def testDelete(self):
        """
        Test cluster delete
        """

        self.assertEqual(self.client.post("delete", json=[0]).json(), [0])

    def testDeleteString(self):
        """
        Test cluster delete with string id
        """

        self.assertEqual(self.client.post("delete", json=["0"]).json(), [0])

    def testIds(self):
        """
        Test id configurations
        """

        # String ids
        self.client.post("add", json=[{"id": "0", "text": "test"}])
        self.assertEqual(self.client.get("index").status_code, 200)

        # Auto ids
        self.client.post("add", json=[{"text": "test"}])
        self.assertEqual(self.client.get("index").status_code, 200)

    def testReindex(self):
        """
        Test cluster reindex
        """

        self.assertEqual(self.client.post("reindex", json={"config": {"path": "sentence-transformers/nli-mpnet-base-v2"}}).status_code, 200)

    def testSearch(self):
        """
        Test cluster search
        """

        # Encode parameters
        params = json.dumps({"x": 1})

        query = urllib.parse.quote("feel good story")
        uid = self.client.get(f"search?query={query}&limit=1&weights=0.5&index=default&parameters={params}&graph=False").json()[0]["id"]
        self.assertEqual(uid, 4)

    def testSearchBatch(self):
        """
        Test cluster batch search
        """

        results = self.client.post(
            "batchsearch",
            json={
                "queries": ["feel good story", "climate change"],
                "limit": 1,
                "weights": 0.5,
                "index": "default",
                "parameters": [{"x": 1}, {"x": 2}],
                "graph": False,
            },
        ).json()

        uids = [result[0]["id"] for result in results]
        self.assertEqual(uids, [4, 1])

    def testSearchLimit(self):
        """
        Test cluster search honors a SQL LIMIT clause
        """

        cluster = Cluster({"shards": ["http://127.0.0.1:8002", "http://127.0.0.1:8003"]})

        # Each shard returns 12 rows, same as a shard running a query with limit 20
        shard = [{"id": x, "score": 1.0 - (x / 100)} for x in range(12)]
        query = "select id, score from txtai where similar('test') limit 20"

        with patch.object(Cluster, "execute", return_value=[shard, shard]):
            self.assertEqual(len(cluster.search(query, 10)), 20)
            self.assertEqual(len(cluster.search(query)), 20)

            # SQL LIMIT takes precedence over the request limit, same as a single index
            self.assertEqual(len(cluster.search(query, 22)), 20)
            self.assertEqual(len(cluster.search(query.replace("limit 20", "limit 2"), 10)), 2)

            # Request limit is used for queries without a LIMIT clause
            self.assertEqual(len(cluster.search("select id, score from txtai where similar('test')", 5)), 5)
            self.assertEqual(len(cluster.search("test")), 10)

            # A request limit below one resolves the same way a single index resolves it
            self.assertEqual(len(cluster.search("test", 0)), 1)
            self.assertEqual(len(cluster.search("test", -5)), 1)

            # A bound LIMIT takes precedence the same as a literal LIMIT
            bound = query.replace("limit 20", "limit :n")
            self.assertEqual(len(cluster.search(bound, parameters={"n": 20})), 20)
            self.assertEqual(len(cluster.search(bound, 10, parameters={"n": "2"})), 2)

            # Request limit is used when the LIMIT parameter isn't bound
            self.assertEqual(len(cluster.search(bound, 5, parameters={"m": 20})), 5)

        with patch.object(Cluster, "execute", return_value=[[shard, shard], [shard, shard]]):
            results = cluster.batchsearch([query, "test"], 10)
            self.assertEqual([len(result) for result in results], [20, 10])

            # Each query resolves its own bound LIMIT
            results = cluster.batchsearch([bound, bound], parameters=[{"n": 20}, {"n": 2}])
            self.assertEqual([len(result) for result in results], [20, 2])

            # A request limit below one resolves the same way a single index resolves it
            self.assertEqual([len(result) for result in cluster.batchsearch(["test"], 0)], [1])
            self.assertEqual([len(result) for result in cluster.batchsearch(["test"], -5)], [1])

    def testSearchOffset(self):
        """
        Test cluster search applies a SQL OFFSET clause to merged shard results
        """

        cluster = Cluster({"shards": ["http://127.0.0.1:8002", "http://127.0.0.1:8003"]})

        # Shards hold the even and odd rows. Each shard applies its own LIMIT and OFFSET clauses.
        shards = [[{"id": x, "n": x} for x in range(start, 20, 2)] for start in (0, 1)]

        def execute(method, action, data=None):
            queries = data[0]["queries"] if method == "post" else urllib.parse.parse_qs(urllib.parse.urlsplit(action).query)["query"]

            results = []
            for rows in shards:
                result = []
                for query in queries:
                    query = SQL()(query)
                    offset = int(query["offset"]) if query["offset"] else 0
                    result.append(rows[offset : offset + int(query["limit"])])

                results.append(result if method == "post" else result[0])

            return results

        query = "select id, n from txtai order by n limit 3 offset %d"
        with patch.object(Cluster, "execute", side_effect=execute):
            self.assertEqual([row["id"] for row in cluster.search(query % 4)], [4, 5, 6])
            self.assertEqual([row["id"] for row in cluster.search(query % 14)], [14, 15, 16])

            # Bound OFFSET and LIMIT values resolve before shards run the query
            bound = "select id, n from txtai order by n limit :limit offset :offset"
            self.assertEqual([row["id"] for row in cluster.search(bound, parameters={"limit": 3, "offset": 4})], [4, 5, 6])

            results = cluster.batchsearch([query % 4, query % 0])
            self.assertEqual([[row["id"] for row in result] for result in results], [[4, 5, 6], [0, 1, 2]])

    def testSearchParameters(self):
        """
        Test cluster search forwards bind parameters with characters that are special in a query string
        """

        parameters = {"x": "a&b+c#d 100%"}
        query = urllib.parse.quote("select id from txtai where text = :x")

        self.client.get(f"search?query={query}&limit=1&parameters={urllib.parse.quote(json.dumps(parameters))}")

        for httpd in [self.httpd1, self.httpd2]:
            path = httpd.requests[-1]
            self.assertTrue(path.startswith("/search?query=select+id"))

            # Shard should receive the same parameters and the graph flag that follows them
            args = urllib.parse.parse_qs(urllib.parse.urlsplit(path).query)
            self.assertEqual(json.loads(args["parameters"][0]), parameters)
            self.assertEqual(args["graph"], ["False"])

    def testSearchWeights(self):
        """
        Test cluster search forwards zero hybrid weights
        """

        query = urllib.parse.quote("feel good story")
        self.client.get(f"search?query={query}&limit=1&weights=0")

        for httpd in [self.httpd1, self.httpd2]:
            args = urllib.parse.parse_qs(urllib.parse.urlsplit(httpd.requests[-1]).query)
            self.assertEqual(args["weights"], ["0.0"])

        self.client.post("batchsearch", json={"queries": ["feel good story", "climate change"], "limit": 1, "weights": 0})

        for httpd in [self.httpd1, self.httpd2]:
            path, data = httpd.requests[-1]
            self.assertEqual(path, "/batchsearch")
            self.assertEqual(data["weights"], 0.0)

    def testShard(self):
        """
        Test sharding handles all id shapes without crashing
        """

        cluster = Cluster({"shards": [{"base": "h1"}, {"base": "h2"}, {"base": "h3"}]})

        # str id, tuple document, empty-string id, int id and a missing id must all be placed.
        documents = [{"id": "doc1"}, (1, "text", None), {"id": ""}, {"id": 0}, {"other": "x"}]
        shards = cluster.shard(documents)

        self.assertEqual(sum(len(shard) for shard in shards), len(documents))

    def testSQL(self):
        """
        Test cluster SQL statement
        """

        query = urllib.parse.quote("select count(*), count(indexid), min(indexid), max(indexid), avg(indexid) from txtai where text='This is a test'")
        self.assertEqual(
            self.client.get(f"search?query={query}").json(),
            [{"count(*)": 28, "count(indexid)": 28, "min(indexid)": 0, "max(indexid)": 14, "avg(indexid)": 182.8 / 28}],
        )

        query = urllib.parse.quote("select count(*), text txt from txtai group by txt order by count(*) desc")
        self.assertEqual(
            self.client.get(f"search?query={query}").json(),
            [{"count(*)": 28, "txt": "And another test"}, {"count(*)": 24, "txt": "This is a test"}],
        )

        query = urllib.parse.quote("select count(*), text from txtai group by text order by count(*) asc")
        self.assertEqual(
            self.client.get(f"search?query={query}").json(),
            [{"count(*)": 24, "text": "This is a test"}, {"count(*)": 28, "text": "And another test"}],
        )

        query = urllib.parse.quote("select count(*) from txtai group by id order by count(*)")
        self.assertEqual(self.client.get(f"search?query={query}").json(), [{"count(*)": 52}])

    def testUpsert(self):
        """
        Test cluster upsert
        """

        # Update data
        self.client.post("add", json=[{"id": 4, "text": "Feel good story: baby panda born"}])
        self.client.get("upsert")

        # Search for best match
        query = "feel good story"
        uid = self.client.get(f"search?query={query}&limit=1").json()[0]["id"]

        self.assertEqual(uid, 4)
