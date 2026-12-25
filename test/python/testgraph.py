"""
Graph module tests
"""

import os
import itertools
import tempfile
import unittest

from unittest.mock import patch

from txtai.archive import ArchiveFactory
from txtai.embeddings import Embeddings
from txtai.graph import Graph, GraphFactory, Query
from txtai.graph.topics import Topics
from txtai.serialize import SerializeFactory


class TestGraph(unittest.TestCase):
    """
    Graph tests.
    """

    @classmethod
    def setUpClass(cls):
        """
        Initialize test data.
        """

        cls.data = [
            "US tops 5 million confirmed virus cases",
            "Canada's last fully intact ice shelf has suddenly collapsed, forming a Manhattan-sized iceberg",
            "Beijing mobilises invasion craft along coast as Taiwan tensions escalate",
            "The National Park Service warns against sacrificing slower friends in a bear attack",
            "Maine man wins $1M from $25 lottery ticket",
            "Make huge profits without work, earn up to $100,000 a day",
        ]

        cls.config = {
            "path": "sentence-transformers/nli-mpnet-base-v2",
            "content": True,
            "functions": [{"name": "graph", "function": "graph.attribute"}],
            "expressions": [
                {"name": "category", "expression": "graph(indexid, 'category')"},
                {"name": "topic", "expression": "graph(indexid, 'topic')"},
                {"name": "topicrank", "expression": "graph(indexid, 'topicrank')"},
            ],
            "graph": {"limit": 5, "minscore": 0.2, "batchsize": 4, "approximate": False, "topics": {"categories": ["News"], "stopwords": ["the"]}},
        }

        # Create embeddings instance
        cls.embeddings = Embeddings(cls.config)

    def testAnalysis(self):
        """
        Test analysis methods
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Graph centrality
        graph = self.embeddings.graph
        centrality = graph.centrality()
        self.assertEqual(list(centrality.keys())[0], 5)

        # Page Rank
        pagerank = graph.pagerank()
        self.assertEqual(list(pagerank.keys())[0], 5)

        # Path between nodes
        path = graph.showpath(4, 5)
        self.assertEqual(len(path), 2)

    def testCommunity(self):
        """
        Test community detection
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Get graph reference
        graph = self.embeddings.graph

        # Rebuild topics with updated graph settings. Every node must land in a topic,
        # including nodes matching none of their community's topic terms.
        graph.config = {"topics": {"algorithm": "greedy"}}
        graph.addtopics()
        self.assertEqual(sum((len(graph.topics[x]) for x in graph.topics)), 6)

        graph.config = {"topics": {"algorithm": "lpa"}}
        graph.addtopics()
        self.assertEqual(sum((len(graph.topics[x]) for x in graph.topics)), 6)

    def testCommunityStopwords(self):
        """
        Test communities where every term is a configured stopword get a generated topic name
        """

        graph = GraphFactory.create({"topics": {"resolution": 1, "stopwords": ["data"]}})
        graph.initialize()

        # Two separate communities that only contain the stopword
        graph.addnodes([(0, {"text": "data data"}), (1, {"text": "data"}), (2, {"text": "data data data"}), (3, {"text": "data"})])
        graph.addedges([(0, 1, {"weight": 1.0}), (2, 3, {"weight": 1.0})])

        graph.addtopics()

        # Communities aren't merged under an empty topic name
        self.assertEqual(sorted(graph.topics), ["topic_0", "topic_1"])
        self.assertEqual(sorted(sorted(x) for x in graph.topics.values()), [[0, 1], [2, 3]])

        # Deleted nodes are removed from their topic
        graph.delete([0])
        self.assertEqual(sorted(sorted(x) for x in graph.topics.values()), [[1], [2, 3]])

    def testCommunityStopwordsCase(self):
        """
        Test configured stopwords are matched case-insensitively
        """

        graph = GraphFactory.create({"topics": {"stopwords": ["Python"]}})
        graph.initialize()

        graph.addnodes([(0, {"text": "Python programming"}), (1, {"text": "Python code"})])
        graph.addedges([(0, 1, {"weight": 1.0})])

        graph.addtopics()

        self.assertTrue(graph.topics)
        self.assertFalse([name for name in graph.topics if "python" in name])

    def testCommunityUnmatchedNodes(self):
        """
        Test that nodes matching none of their community's topic terms are still kept
        """

        graph = GraphFactory.create({})
        graph.initialize()

        # Three nodes share vocabulary, one shares none of it
        texts = {
            "n1": "machine learning models train on data",
            "n2": "machine learning training data pipelines",
            "n3": "learning models and training data",
            "unmatched": "zzz",
        }
        for uid, text in texts.items():
            graph.addnode(uid, text=text)

        community = list(texts)
        centrality = {"n1": 0.9, "n2": 0.8, "n3": 0.7, "unmatched": 0.1}

        topics = Topics({"labels": "bm25", "terms": 4})
        _, members = topics.score(graph, 0, community, centrality)

        # No node may be dropped - term search only scores nodes matching a topic term
        self.assertEqual(sorted(members), sorted(community))

        # Scored nodes still rank ahead of unmatched ones
        self.assertEqual(members[-1], "unmatched")

    def testCopyAttributesReserved(self):
        """
        Test copied attributes don't replace the node id and data fields
        """

        graph = GraphFactory.create({"copyattributes": True})
        graph.insert([("a", {"text": "red apple", "id": "other", "data": {"x": 1}, "info": 2}, None)])

        node = graph.node(0)
        self.assertEqual(node["id"], "a")
        self.assertEqual(node["data"], "red apple")
        self.assertEqual(node["info"], 2)

    def testCustomBackend(self):
        """
        Test resolving a custom backend
        """

        graph = GraphFactory.create({"backend": "txtai.graph.NetworkX"})
        graph.initialize()
        self.assertIsNotNone(graph)

    def testCustomBackendInvalid(self):
        """
        Test resolving an invalid backend
        """

        with self.assertRaises(ImportError):
            graph = GraphFactory.create({"backend": "pprint.pprint"})
            graph.initialize()

    def testCustomBackendNotFound(self):
        """
        Test resolving an unresolvable backend
        """

        with self.assertRaises(ImportError):
            graph = GraphFactory.create({"backend": "notfound.graph"})
            graph.initialize()

    def testCypherKeywordFormatting(self):
        """
        Test that valid Cypher formatting variants reach the graph search
        """

        embeddings = Embeddings(keyword=True, content=True, graph={"backend": "networkx", "limit": 1})
        embeddings.index([("0", "machine learning", None), ("1", "machine learning applications", None)])

        for query in ("match (n) return n.id", "MATCH\t(n)\nRETURN\n n.id"):
            with self.subTest(query=query):
                self.assertCountEqual(embeddings.search(query), [{"n.id": "0"}, {"n.id": "1"}])

        results = embeddings.search("machine learning")
        self.assertCountEqual([row["id"] for row in results], ["0", "1"])

    def testDatabase(self):
        """
        Test creating a Graph backed by a relational database
        """

        # Generate graph database
        path = os.path.join(tempfile.gettempdir(), "graph.sqlite")
        graph = GraphFactory.create({"backend": "rdbms", "url": f"sqlite:///{path}", "schema": "txtai"})

        # Initialize the graph
        graph.initialize()

        for x in range(5):
            graph.addnode(x, field=x)

        for x, y in itertools.combinations(range(5), 2):
            graph.addedge(x, y)

        # Test methods
        self.assertEqual(list(graph.scan()), [str(x) for x in range(5)])
        self.assertEqual(list(graph.scan(attribute="field")), [str(x) for x in range(5)])
        self.assertEqual(list(graph.filter([0]).scan()), [0])

        # Attribute changes must be written through to the database
        graph.addattribute(0, "field", "updated")
        graph.addattribute(0, "label", "new")
        graph.addattribute(1, "label", "removed")
        self.assertEqual(graph.removeattribute(1, "label"), "removed")
        self.assertIsNone(graph.removeattribute(1, "label"))

        # Test save/load
        graph.save(None)
        graph.load(None)
        self.assertEqual(list(graph.scan()), [str(x) for x in range(5)])
        self.assertEqual(graph.node(0), {"field": "updated", "label": "new"})
        self.assertEqual(graph.node(1), {"field": 1})
        self.assertEqual(graph.edgecount(), 10)

        # Test remove node
        graph.delete([0])
        self.assertFalse(graph.hasnode(0))
        self.assertFalse(graph.hasedge(0))

        # Close graph
        graph.close()

    def testDatabaseTopics(self):
        """
        Test topic modeling and save/load on a Graph backed by a relational database
        """

        def similarity(texts, _labels):
            # Dummy similarity - every topic maps to the first category
            return [[(0, 0.9)] for _ in texts]

        # Two-triangle graph with weighted edges
        texts = {
            0: "apple fruit orchard harvest",
            1: "apple banana fruit salad",
            2: "fruit juice apple pie",
            3: "car engine vehicle road",
            4: "car truck vehicle highway",
            5: "vehicle bus car driver",
        }
        edges = [(0, 1, 0.9), (0, 2, 0.8), (1, 2, 0.85), (3, 4, 0.9), (3, 5, 0.7), (4, 5, 0.8)]

        # Generate graph database
        path = os.path.join(tempfile.gettempdir(), "graph-topics.sqlite")
        if os.path.exists(path):
            os.remove(path)

        graph = GraphFactory.create({"backend": "rdbms", "url": f"sqlite:///{path}"})
        graph.initialize()

        for uid, text in texts.items():
            graph.addnode(uid, text=text)

        for source, target, weight in edges:
            graph.addedge(source, target, weight=weight)

        # Integer ids work for edge lookups
        self.assertTrue(graph.hasedge(0, 1))
        self.assertTrue(graph.hasedge("0", "1"))

        # Adding each edge in the reverse direction must not double-count
        for source, target, weight in edges:
            graph.addedge(target, source, weight=weight)
        self.assertEqual(graph.edgecount(), 6)

        # Same graph on the NetworkX backend, for comparison
        networkx = GraphFactory.create({"backend": "networkx"})
        networkx.initialize()

        for uid, text in texts.items():
            networkx.addnode(uid, text=text)

        for source, target, weight in edges:
            networkx.addedge(source, target, weight=weight)

        # Weighted degree and centrality match the NetworkX backend
        degrees = {int(node): degree for node, degree in dict(graph.backend.degree(weight="weight")).items()}
        self.assertEqual(degrees, dict(networkx.backend.degree(weight="weight")))

        centrality = {int(node): score for node, score in graph.centrality().items()}
        self.assertEqual(centrality, networkx.centrality())

        # Topic modeling works for each algorithm and matches NetworkX communities
        for algorithm in ["louvain", "greedy", "lpa"]:
            config = {"topics": {"algorithm": algorithm, "categories": ["News"]}} if algorithm != "louvain" else {"topics": {"categories": ["News"]}}
            graph.config = config
            graph.addtopics(similarity)
            self.assertTrue(graph.topics)
            self.assertEqual(graph.categories, ["News"] * len(graph.topics))

            networkx.config = config
            networkx.addtopics(similarity)
            self.assertEqual(
                sorted([sorted(map(str, community)) for community in graph.topics.values()]),
                sorted([sorted(map(str, community)) for community in networkx.topics.values()]),
            )

        # Topics and categories survive a save/load round-trip
        graph.topics = {"apple_fruit": [0, 1, 2], "car_vehicle": [3, 4, 5]}
        graph.categories = ["food", "transport"]

        sidecar = os.path.join(tempfile.gettempdir(), "graph-topics")
        if os.path.exists(sidecar):
            os.remove(sidecar)

        graph.save(sidecar)
        graph.close()

        graph = GraphFactory.create({"backend": "rdbms", "url": f"sqlite:///{path}"})
        graph.load(sidecar)
        self.assertEqual(graph.topics, {"apple_fruit": [0, 1, 2], "car_vehicle": [3, 4, 5]})
        self.assertEqual(graph.categories, ["food", "transport"])
        self.assertEqual(graph.edgecount(), 6)
        self.assertTrue(graph.hasedge(0, 1))

        # Legacy save/load without a path still works
        graph.save(None)
        graph.load(None)
        self.assertEqual(graph.topics, {"apple_fruit": [0, 1, 2], "car_vehicle": [3, 4, 5]})
        self.assertEqual(graph.categories, ["food", "transport"])

        # Close graphs
        graph.close()
        networkx.close()

    def testDefault(self):
        """
        Test embeddings default graph setting
        """

        embeddings = Embeddings(content=True, graph=True)
        embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        self.assertEqual(embeddings.graph.count(), len(self.data))

    def testDelete(self):
        """
        Test delete
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Delete row
        self.embeddings.delete([4])

        # Validate counts
        graph = self.embeddings.graph
        self.assertEqual(graph.count(), 5)
        self.assertEqual(graph.edgecount(), 1)
        self.assertEqual(sum((len(graph.topics[x]) for x in graph.topics)), 5)
        self.assertEqual(len(graph.categories), 5)

    def testDeleteCategories(self):
        """
        Test categories stay aligned with topics after a delete removes a topic
        """

        def transform(texts):
            return [[float(word in text) for word in ["fruit", "apple", "vehicle", "car", "animal", "dog"]] for text in texts]

        embeddings = Embeddings(
            {"method": "external", "transform": transform, "content": True, "graph": {"topics": {"categories": ["fruit", "vehicle", "animal"]}}}
        )
        embeddings.index(["fruit apple", "vehicle car", "animal dog"])

        # Delete the only node in the first topic
        embeddings.delete([0])
        self.assertEqual(embeddings.graph.categories, ["vehicle", "animal"])
        self.assertEqual(embeddings.search("animal dog", 1, graph=True).categories, ["animal"])

    def testDeleteTopicRank(self):
        """
        Test topic ranks match topic positions after a delete
        """

        embeddings = Embeddings(
            {
                "method": "external",
                "transform": lambda texts: [[1.0, 0.0] for _ in texts],
                "content": True,
                "functions": [{"name": "graph", "function": "graph.attribute"}],
                "expressions": [{"name": "topicrank", "expression": "graph(indexid, 'topicrank')"}],
                "graph": {"approximate": False, "topics": {"algorithm": "louvain", "resolution": 1}},
            }
        )
        embeddings.index(["apple one", "apple two", "apple three", "apple four"])

        # Delete the top ranked node and a node in the middle of the topic
        graph = embeddings.graph
        ids = list(graph.topics.values())[0]
        embeddings.delete([ids[0], ids[2]])

        ids = list(graph.topics.values())[0]
        self.assertEqual(len(ids), 2)
        self.assertEqual([graph.attribute(x, "topicrank") for x in ids], [0, 1])
        self.assertEqual(len(embeddings.search("select id from txtai where topicrank = 0")), 1)

        # New nodes are ranked last
        embeddings.upsert([(10, "apple five", None)])
        ids = list(graph.topics.values())[0]
        self.assertEqual([graph.attribute(x, "topicrank") for x in ids], [0, 1, 2])

    def testDissimilar(self):
        """
        Test dissimilar search with graph indexing and similar clauses
        """

        # Graph indexing searches document text as-is
        self.embeddings.index([(uid, f"-{text}" if uid == 3 else text, None) for uid, text in enumerate(self.data)])
        self.assertEqual(self.embeddings.graph.edgecount(), 2)

        # Dissimilar similar clause
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])
        results = self.embeddings.search(
            """
            MATCH (A)
            WHERE SIMILAR(A, "-lottery ticket")
            RETURN A
            ORDER BY A.score DESC
            LIMIT 1
        """,
            graph=True,
        )
        self.assertEqual(list(results.scan())[0], 3)

    def testEdges(self):
        """
        Test edges
        """

        # Create graph
        graph = GraphFactory.create({})
        graph.initialize()
        graph.addedge(0, 1)

        # Test edge exists
        self.assertTrue(graph.hasedge(0))
        self.assertTrue(graph.hasedge(0, 1))

    def testEdgesNoWeight(self):
        """
        Test shortest path with edges that have no weight attribute
        """

        # Create graph
        graph = GraphFactory.create({})
        graph.initialize()

        # Path 0 -> 1 -> 2 without weights and a weighted shortcut 0 -> 2
        graph.addedge(0, 1)
        graph.addedge(1, 2)
        self.assertEqual(graph.showpath(0, 2), [0, 1, 2])

        graph.addedge(0, 2, weight=0.5)
        self.assertEqual(graph.showpath(0, 2), [0, 2])

    def testFilter(self):
        """
        Test creating filtered subgraphs
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Validate counts
        graph = self.embeddings.search("feel good story", graph=True)
        self.assertEqual(graph.count(), 3)
        self.assertEqual(graph.edgecount(), 2)

        # Validate non-existent node ids handled
        graph = graph.filter(range(len(self.data)))
        self.assertTrue(graph.hasnode(4))
        self.assertFalse(graph.hasnode(1))

    def testFunction(self):
        """
        Test running graph functions with SQL
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Test function
        result = self.embeddings.search("select category, topic, topicrank from txtai where id = 0", 1)[0]

        # Check columns have a value
        self.assertIsNotNone(result["category"])
        self.assertIsNotNone(result["topic"])
        self.assertIsNotNone(result["topicrank"])

    def testFunctionReindex(self):
        """
        Test running graph functions with SQL after reindex
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Test functions reset with a reindex
        self.embeddings.reindex(self.embeddings.config)

        # Test function
        result = self.embeddings.search("select category, topic, topicrank from txtai where id = 0", 1)[0]

        # Check columns have a value
        self.assertIsNotNone(result["category"])
        self.assertIsNotNone(result["topic"])
        self.assertIsNotNone(result["topicrank"])

    def testIndex(self):
        """
        Test index
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Validate counts
        graph = self.embeddings.graph
        self.assertEqual(graph.count(), 6)
        self.assertEqual(graph.edgecount(), 2)
        self.assertEqual(len(graph.topics), 6)
        self.assertEqual(len(graph.categories), 6)

    def testInferTopics(self):
        """
        Test inferring topics when most neighbors have no topic
        """

        graph = GraphFactory.create({"backend": "networkx"})
        graph.initialize()
        graph.topics = {"t": [0]}

        graph.addnode(0, topic="t", topicrank=0, category="c")
        for x in range(1, 4):
            graph.addnode(x, updated=True)
        graph.addnode(4, updated=True)

        for x, y in [(1, 2), (2, 3), (1, 3), (1, 0)]:
            graph.addedge(x, y)

        graph.infertopics()

        self.assertEqual([graph.attribute(x, "topic") for x in range(4)], ["t"] * 4)
        self.assertEqual(graph.topics["t"], [0, 1, 2, 3])
        self.assertEqual(graph.attribute(1, "category"), "c")
        self.assertIsNone(graph.attribute(4, "topic"))

    @patch.dict(os.environ, {"ALLOW_PICKLE": "True"})
    def testLegacy(self):
        """
        Test loading a legacy graph in TAR format
        """

        # Create graph
        graph = GraphFactory.create({})
        graph.initialize()
        graph.addedge(0, 1)

        categories = ["C1"]
        topics = {"T1": [0, 1]}

        serializer = SerializeFactory.create("pickle", allowpickle=True)

        # Save files to temporary directory and combine into TAR
        path = os.path.join(tempfile.gettempdir(), "graph.tar")
        with tempfile.TemporaryDirectory() as directory:
            # Save graph
            serializer.save(graph.backend, f"{directory}/graph")

            # Save categories, if necessary
            serializer.save(categories, f"{directory}/categories")

            # Save topics, if necessary
            serializer.save(topics, f"{directory}/topics")

            # Pack files
            archive = ArchiveFactory.create(directory)
            archive.save(path, "tar")

        # Load loading legacy format
        graph = GraphFactory.create({})
        graph.load(path)

        # Validate graph data is correct
        self.assertEqual(graph.count(), 2)
        self.assertEqual(graph.edgecount(), 1)
        self.assertEqual(graph.topics, topics)
        self.assertEqual(graph.categories, categories)

    def testNotImplemented(self):
        """
        Test exceptions for non-implemented methods
        """

        graph = Graph({})

        self.assertRaises(NotImplementedError, graph.create)
        self.assertRaises(NotImplementedError, graph.count)
        self.assertRaises(NotImplementedError, graph.scan, None)
        self.assertRaises(NotImplementedError, graph.node, None)
        self.assertRaises(NotImplementedError, graph.addnode, None)
        self.assertRaises(NotImplementedError, graph.addnodes, None)
        self.assertRaises(NotImplementedError, graph.removenode, None)
        self.assertRaises(NotImplementedError, graph.hasnode, None)
        self.assertRaises(NotImplementedError, graph.attribute, None, None)
        self.assertRaises(NotImplementedError, graph.addattribute, None, None, None)
        self.assertRaises(NotImplementedError, graph.removeattribute, None, None)
        self.assertRaises(NotImplementedError, graph.edgecount)
        self.assertRaises(NotImplementedError, graph.edges, None)
        self.assertRaises(NotImplementedError, graph.addedge, None, None)
        self.assertRaises(NotImplementedError, graph.addedges, None)
        self.assertRaises(NotImplementedError, graph.hasedge, None, None)
        self.assertRaises(NotImplementedError, graph.centrality)
        self.assertRaises(NotImplementedError, graph.pagerank)
        self.assertRaises(NotImplementedError, graph.showpath, None, None)
        self.assertRaises(NotImplementedError, graph.isquery, None)
        self.assertRaises(NotImplementedError, graph.parse, None)
        self.assertRaises(NotImplementedError, graph.search, None)
        self.assertRaises(NotImplementedError, graph.communities, None)
        self.assertRaises(NotImplementedError, graph.load, None)
        self.assertRaises(NotImplementedError, graph.save, None)
        self.assertRaises(NotImplementedError, graph.loaddict, None)
        self.assertRaises(NotImplementedError, graph.savedict)

    def testRelationships(self):
        """
        Test manually-provided relationships
        """

        # Create relationships for id 0
        relationships = [{"id": f"ID{x}"} for x in range(1, len(self.data))]

        # Test with content enabled
        self.embeddings.index({"id": f"ID{i}", "text": x, "relationships": relationships if i == 0 else None} for i, x in enumerate(self.data))
        self.assertEqual(len(self.embeddings.graph.edges(0)), len(self.data) - 1)

        # Test with content disabled
        config = self.config.copy()
        config["content"] = False

        embeddings = Embeddings(config)
        embeddings.index({"id": f"ID{i}", "text": x, "relationships": relationships if i == 0 else None} for i, x in enumerate(self.data))
        self.assertEqual(len(embeddings.graph.edges(0)), len(self.data) - 1)
        embeddings.close()

    def testRelationshipsIntIds(self):
        """
        Test manually-provided relationships with integer ids and content disabled
        """

        cases = [
            (True, (0, 1)),
            (False, ("0", "1")),
            (False, (0, 1)),
        ]

        for content, ids in cases:
            embeddings = Embeddings(keyword=True, content=content, graph={"minscore": 1.0})
            embeddings.index(
                [
                    {"id": ids[0], "text": "apple", "relationships": [{"id": ids[1], "weight": 0.7}]},
                    {"id": ids[1], "text": "banana"},
                ]
            )
            self.assertEqual(embeddings.graph.edgecount(), 1)
            embeddings.close()

    def testRelationshipsInvalid(self):
        """
        Test manually-provided relationships with no matching id
        """

        # Create relationships for id 0
        relationships = [{"id": "INVALID"}]

        # Index with invalid relationship
        self.embeddings.index({"text": x, "relationships": relationships if i == 0 else None} for i, x in enumerate(self.data))

        # Validate only relationship is semantically-derived
        edges = list(self.embeddings.graph.edges(0))
        self.assertTrue(len(edges) == 1 and edges[0] != "INVALID")

    def testResetTopics(self):
        """
        Test resetting of topics
        """

        # Create an index for the list of text
        self.embeddings.index([(1, "text", None)])
        self.embeddings.upsert([(1, "graph", None)])
        self.assertEqual(list(self.embeddings.graph.topics.keys()), ["graph"])

    def testSave(self):
        """
        Test save
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Generate temp file path
        index = os.path.join(tempfile.gettempdir(), "graph")

        # Save and reload index
        self.embeddings.save(index)
        self.embeddings.load(index)

        # Validate counts
        graph = self.embeddings.graph
        self.assertEqual(graph.count(), 6)
        self.assertEqual(graph.edgecount(), 2)
        self.assertEqual(sum((len(graph.topics[x]) for x in graph.topics)), 6)
        self.assertEqual(len(graph.categories), 6)

    def testSaveDict(self):
        """
        Test loading and saving to dictionaries
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Validate counts
        graph = self.embeddings.graph
        count, edgecount = graph.count(), graph.edgecount()

        # Save and reload graph as dict
        data = graph.savedict()
        graph.loaddict(data)

        # Validate counts
        self.assertEqual(graph.count(), count)
        self.assertEqual(graph.edgecount(), edgecount)

    def testSearch(self):
        """
        Test search
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Run standard search
        results = self.embeddings.search(
            """
            MATCH (A)-[]->(B)
            RETURN A, B
        """
        )
        self.assertEqual(len(results), 3)

        # Run path search
        results = self.embeddings.search(
            """
            MATCH P=()-[]->()
            RETURN P
        """
        )
        self.assertEqual(len(results), 3)

        # Run graph search
        g = self.embeddings.search(
            """
            MATCH (A)-[]->(B)
            RETURN A, ID(B)
        """,
            graph=True,
        )
        self.assertEqual(g.count(), 3)

        # Run path search
        results = self.embeddings.search(
            """
            MATCH P=()-[]->()
            RETURN P
        """,
            graph=True,
        )
        self.assertEqual(g.count(), 3)

        # Run similar search
        results = self.embeddings.search(
            """
            MATCH P=(A)-[]->()
            WHERE SIMILAR(A, "feel good story")
            RETURN A
            ORDER BY A.score DESC
            LIMIT 1
        """,
            graph=True,
        )
        self.assertEqual(list(results.scan())[0], 4)

    def testSearchBatch(self):
        """
        Test batch search
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Run standard search
        results = self.embeddings.batchsearch(
            [
                """
            MATCH (A)-[]->(B)
            RETURN A, B
        """
            ]
        )
        self.assertEqual(len(results[0]), 3)

    def testSearchBatchLimit(self):
        """
        Test each graph query in a batch keeps its own limit
        """

        embeddings = Embeddings({"keyword": True, "content": True, "graph": True})
        embeddings.index([f"{word} pie" for word in ["apple", "banana", "cherry", "date", "elder", "fig"]])

        # The largest query limit must not be applied to the other queries in the batch
        queries = [
            "MATCH (A) WHERE SIMILAR(A, 'pie') RETURN A.id LIMIT 5",
            "MATCH (A) WHERE SIMILAR(A, 'pie') RETURN A.id",
            "MATCH (A) RETURN A.id",
            "MATCH (A) RETURN A.id LIMIT 1",
        ]
        results = embeddings.batchsearch(queries, 2)

        self.assertEqual([len(result) for result in results], [5, 2, 2, 1])
        self.assertEqual(results, [embeddings.search(query, 2) for query in queries])

        # Graph results
        results = embeddings.batchsearch([query.replace("A.id", "A") for query in queries], 2, graph=True)
        self.assertEqual([result.count() for result in results], [5, 2, 2, 1])

        # Empty batch
        self.assertEqual(embeddings.batchsearch([], 2), [])

        embeddings.close()

    def testSearchGraphPath(self):
        """
        Test path search returning a graph keeps node id 0
        """

        graph = GraphFactory.create({})
        graph.initialize()

        # Build a path 0 -> 1 -> 2
        for uid in range(3):
            graph.addnode(uid, id=str(uid))

        graph.addedge(0, 1, weight=0.9)
        graph.addedge(1, 2, weight=0.8)

        # Run path search
        results = graph.search(
            """
            MATCH P=()-[]->()
            RETURN P
        """,
            10,
            graph=True,
        )

        self.assertEqual(sorted(results.scan()), [0, 1, 2])
        self.assertEqual(results.edgecount(), 2)

    def testSearchGraphRelationship(self):
        """
        Test graph search with a returned relationship
        """

        graph = GraphFactory.create({})
        graph.initialize()

        # Build a path 0 -> 1 -> 2
        for uid in range(3):
            graph.addnode(uid, id=str(uid))

        graph.addedge(0, 1, weight=0.9)
        graph.addedge(1, 2, weight=0.8)

        # Relationships have no id, only nodes are selected
        results = graph.search("MATCH (A)-[R]->(B) RETURN A, R, B", 10, graph=True)

        self.assertEqual(sorted(results.scan()), [0, 1, 2])
        self.assertEqual(results.edgecount(), 2)

    def testSearchLimitZero(self):
        """
        Test that a computed limit of 0 (e.g. remaining page slots or a quota) returns no results instead of
        falling back to the default
        """

        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        results = self.embeddings.search(
            """
            MATCH (A)-[]->(B)
            RETURN A, B
        """,
            limit=0,
        )
        self.assertEqual(len(results), 0)

    def testSearchManySimilar(self):
        """
        Test a graph query with more than 10 similar clauses
        """

        words = ["apple", "banana", "cherry", "date", "elder", "fig", "grape", "honey", "ice", "jack", "kiwi", "lemon"]

        embeddings = Embeddings({"keyword": True, "content": True, "graph": True})
        embeddings.index([(uid, f"{word} pie", None) for uid, word in enumerate(words)])

        where = " OR ".join(f"SIMILAR(A, '{word}')" for word in words[:11])
        results = embeddings.search(f"MATCH (A) WHERE {where} RETURN A.id", 20)
        self.assertEqual(sorted(x["A.id"] for x in results), list(range(11)))

    def testSearchNoContent(self):
        """
        Test a similar clause with content disabled
        """

        embeddings = Embeddings({"keyword": True, "graph": True})

        # String ids
        embeddings.index([("a", "apple pie", None), ("b", "banana bread", None), ("c", "cherry tart", None), ("d", "apple juice", None)])
        results = embeddings.search("MATCH (A) WHERE SIMILAR(A, 'apple') RETURN A.id ORDER BY A.id")
        self.assertEqual([x["A.id"] for x in results], ["a", "d"])

        # Integer ids that differ from the index ids
        embeddings.index([(1, "apple pie", None), (2, "banana bread", None), (3, "cherry tart", None), (0, "apple juice", None)])
        results = embeddings.search("MATCH (A) WHERE SIMILAR(A, 'apple') RETURN A.id ORDER BY A.id")
        self.assertEqual([x["A.id"] for x in results], [0, 1])

    def testSearchQuoted(self):
        """
        Test similar clauses with quoted text containing commas, quotes and parentheses
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        for text in ["feel good story, (really)", 'feel "good" story']:
            results = self.embeddings.search(
                f"""
                MATCH P=(A)-[]->()
                WHERE SIMILAR(A, '{text}', 5)
                RETURN A
                ORDER BY A.score DESC
                LIMIT 1
            """,
                graph=True,
            )
            self.assertEqual(list(results.scan())[0], 4)

    def testSearchQuotedParse(self):
        """
        Test parsing of similar clause parameters with quotes, whitespace and multiple clauses
        """

        query = Query()

        parse = query.parse("MATCH (A) WHERE similar(A, 'x'\n) RETURN A")
        self.assertEqual(parse["similar"], [["x"]])

        parse = query.parse("MATCH (A), (B) WHERE SIMILAR(A, \"it's, ok\", 5) AND SIMILAR(B, 'a)b', 3) RETURN A")
        self.assertEqual(parse["nodes"], ["A", "B"])
        self.assertEqual(parse["similar"], [["it's, ok", "5"], ["a)b", "3"]])

        parse = query.parse("MATCH (A) WHERE SIMILAR(A, 'a, (b', 3) AND SIMILAR(A, 'c', 2) RETURN A")
        self.assertEqual(parse["query"], "MATCH (A) WHERE __SIMILAR__0 AND __SIMILAR__1 RETURN A")
        self.assertEqual(parse["similar"], [["a, (b", "3"], ["c", "2"]])

    def testSearchSkip(self):
        """
        Test a SKIP clause with a similar clause
        """

        # Longer documents score lower, which sorts the results by id
        embeddings = Embeddings({"keyword": True, "content": True, "graph": True})
        embeddings.index([(uid, "apple " + "pie " * uid, None) for uid in range(40)])

        # SKIP 30 is past the default of 10x the query limit as candidates
        results = embeddings.search("MATCH (A) WHERE SIMILAR(A, 'apple') RETURN A.id ORDER BY A.score DESC SKIP 30 LIMIT 3")
        self.assertEqual([x["A.id"] for x in results], [30, 31, 32])

        # A tie-breaker after A.score DESC pages the same way
        results = embeddings.search("MATCH (A) WHERE SIMILAR(A, 'apple') RETURN A.id ORDER BY A.score DESC, A.id SKIP 30 LIMIT 3")
        self.assertEqual([x["A.id"] for x in results], [30, 31, 32])

        # Keywords are not case sensitive
        results = embeddings.search("MATCH (A) WHERE SIMILAR(A, 'apple') RETURN A.id Order By A.score Desc Skip 30 Limit 3")
        self.assertEqual([x["A.id"] for x in results], [30, 31, 32])

        # Any other ORDER BY sorts the same 30 candidates on every page
        for orderby in ["A.id DESC", "A.id DESC, A.score DESC", "A.score"]:
            results = embeddings.search(f"MATCH (A) WHERE SIMILAR(A, 'apple') RETURN A.id ORDER BY {orderby} SKIP 3 LIMIT 3")
            self.assertEqual([x["A.id"] for x in results], [26, 25, 24])

    def testSimple(self):
        """
        Test creating a simple graph
        """

        graph = GraphFactory.create({"topics": {}})

        # Initialize the graph
        graph.initialize()

        for x in range(5):
            graph.addnode(x)

        for x, y in itertools.combinations(range(5), 2):
            graph.addedge(x, y)

        # Validate counts
        self.assertEqual(graph.count(), 5)
        self.assertEqual(graph.edgecount(), 10)

        # Test missing edge
        self.assertIsNone(graph.edges(100))

        # Test topics with no text
        graph.addtopics()
        self.assertEqual(len(graph.topics), 5)

    def testSubindex(self):
        """
        Test subindex
        """

        # Build data array
        data = [(uid, text, None) for uid, text in enumerate(self.data)]

        embeddings = Embeddings(
            {
                "content": True,
                "functions": [{"name": "graph", "function": "indexes.index1.graph.attribute"}],
                "expressions": [
                    {"name": "category", "expression": "graph(indexid, 'category')"},
                    {"name": "topic", "expression": "graph(indexid, 'topic')"},
                    {"name": "topicrank", "expression": "graph(indexid, 'topicrank')"},
                ],
                "indexes": {
                    "index1": {
                        "path": "sentence-transformers/nli-mpnet-base-v2",
                        "graph": {
                            "limit": 5,
                            "minscore": 0.2,
                            "batchsize": 4,
                            "approximate": False,
                            "topics": {"categories": ["News"], "stopwords": ["the"]},
                        },
                    }
                },
            }
        )

        # Create an index for the list of text
        embeddings.index(data)

        # Test function
        result = embeddings.search("select id, category, topic, topicrank from txtai where id = 0", 1)[0]

        # Check columns have a value
        self.assertIsNotNone(result["category"])
        self.assertIsNotNone(result["topic"])
        self.assertIsNotNone(result["topicrank"])

        # Update data
        data[0] = (0, "Feel good story: lottery winner announced", None)
        embeddings.upsert([data[0]])

        # Test function
        result = embeddings.search("select id, category, topic, topicrank from txtai where id = 0", 1)[0]

        # Check columns have a value
        self.assertIsNotNone(result["category"])
        self.assertIsNotNone(result["topic"])
        self.assertIsNotNone(result["topicrank"])

    def testTopicLabelCollision(self):
        """
        Distinct term sets that generate the same label must retain all members
        """

        topics = Topics({})
        entries = [(["a_b", "c"], [1, 2]), (["other"], [3, 4, 5]), (["a", "b_c"], [6, 7])]
        result = topics.merge(entries)
        self.assertEqual(list(result), ["a_b_c", "other"])
        self.assertEqual(result["a_b_c"], [1, 2, 6, 7])
        self.assertEqual(result["other"], [3, 4, 5])

    def testTopicReorderedTerms(self):
        """
        Equal term sets still merge regardless of their order
        """

        topics = Topics({})
        result = topics.merge([(["one", "two"], [1]), (["two", "one"], [2])])
        self.assertEqual(result, {"one_two": [1, 2]})

    def testUpsert(self):
        """
        Test upsert
        """

        # Update data
        self.embeddings.upsert([(0, {"text": "Canadian ice shelf collapses".split()}, None)])

        # Validate counts
        graph = self.embeddings.graph
        self.assertEqual(graph.count(), 6)
        self.assertEqual(graph.edgecount(), 2)
        self.assertEqual(sum((len(graph.topics[x]) for x in graph.topics)), 6)
        self.assertEqual(len(graph.categories), 5)
