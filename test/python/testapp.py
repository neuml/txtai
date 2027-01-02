"""
Application module tests
"""

import os
import tempfile
import unittest
import types

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import MagicMock, patch

from txtai.app import Application
from txtai.embeddings import Documents, Embeddings
from txtai.pipeline import Pipeline


class TestApp(unittest.TestCase):
    """
    Application tests.
    """

    @patch("txtai.app.base.Documents", wraps=Documents)
    def testAddEmpty(self, documents):
        """
        Test adding an empty batch before a batch with data
        """

        app = Application(
            """
            writable: true
            embeddings:
                keyword: true
                content: true
        """
        )

        app.add([])
        app.add([{"id": 0, "text": "hello world"}])

        # Both batches share one documents queue, no temporary file is left behind
        self.assertEqual(documents.call_count, 1)

        app.index()
        self.assertEqual(app.search("hello")[0]["text"], "hello world")

    def testBuiltinFunction(self):
        """
        Test zero-argument builtin SQL functions with direct and application configuration
        """

        for application in (False, True):
            with self.subTest(application=application):
                if application:
                    embeddings = Application(
                        """
                        embeddings:
                            defaults: false
                            content: true
                            functions:
                                - {name: processid, function: os.getpid, argcount: 0}
                        """
                    ).embeddings
                else:
                    embeddings = Embeddings(defaults=False, content=True, functions=[{"name": "processid", "function": "os.getpid", "argcount": 0}])

                try:
                    embeddings.index(["note"])
                    self.assertEqual(embeddings.search("select processid() pid from txtai")[0]["pid"], os.getpid())
                finally:
                    embeddings.close()

    def testConcurrentFlush(self):
        """
        A caller waiting for the lock can find its document queue already flushed
        """

        for operation in ("index", "upsert"):
            with self.subTest(operation=operation):
                self.checkConcurrentFlush(operation)

    def checkConcurrentFlush(self, operation):
        """Check two callers flushing the same queue."""

        app = Application({"writable": True, "embeddings": {"keyword": True, "content": True}})
        app.add([{"id": "doc", "text": "apple"}])
        waiting = Event()
        lock = app.lock

        def acquire():
            waiting.set()
            return lock.acquire()

        # Hold the real lock until the second caller is ready to flush.
        with ThreadPoolExecutor(max_workers=1) as pool, patch.object(app, "lock", MagicMock()) as gate:
            gate.__enter__.side_effect = acquire
            gate.__exit__.side_effect = lambda *_: lock.release()
            with lock:
                flush = getattr(app, operation)
                future = pool.submit(flush)
                self.assertTrue(waiting.wait(5))
                flush()
            future.result(timeout=5)

        self.assertEqual(app.search("apple")[0]["id"], "doc")
        app.embeddings.close()

    def testConfig(self):
        """
        Test a file not found config exception
        """

        with self.assertRaises(FileNotFoundError):
            Application.read("No file here")

    def testDescribe(self):
        """
        Test describing an application
        """

        app = Application(
            """
            writable: true
            embeddings:
                keyword: true
                content: true
            testapp.TestPipeline:
                application:
            workflow:
                flow:
                    tasks:
                        - nop
        """
        )

        with app.embeddings:
            app.add(["alpha", "beta"])
            app.index()

            description = app.describe()
            self.assertEqual(description["embeddings"]["count"], 2)
            self.assertTrue(description["embeddings"]["sparse"])
            self.assertTrue(description["embeddings"]["content"])
            self.assertFalse(description["embeddings"]["dense"])
            self.assertEqual(description["pipelines"], ["testapp.TestPipeline"])
            self.assertEqual(description["workflows"], ["flow"])
            self.assertEqual(description["agents"], [])

        # No embeddings index
        self.assertIsNone(Application("workflow: {}").describe()["embeddings"])

    def testParameter(self):
        """
        Test resolving application parameter
        """

        app = Application(
            """
            testapp.TestPipeline:
                application:
        """
        )

        # Check that application instance is not None
        self.assertIsNotNone(app.pipelines["testapp.TestPipeline"].application)

    def testPipelineLock(self):
        """
        Test that pipeline searches hold the application lock and LLM calls don't
        """

        def locked():
            def available():
                return app.lock.acquire(blocking=False) and app.lock.release() is None

            # The lock is reentrant, check it from another thread
            with ThreadPoolExecutor(1) as executor:
                return not executor.submit(available).result()

        def llm(prompts):
            calls.append(("llm", locked()))
            return prompts

        def search(queries, *_, **__):
            calls.append(("search", locked()))
            return [[{"id": "0", "text": "alpha", "score": 1.0}] for _ in queries]

        app = Application(
            {
                "embeddings": {"keyword": True, "content": True},
                "extractor": {"path": llm},
                "rag": {"path": llm},
                "similarity": {"path": "neuml/colbert-bert-tiny", "lateencode": True},
                "reranker": None,
            }
        )
        with patch.object(app.embeddings, "batchsearch", search):
            calls = []
            app.pipeline("rag", "alpha")
            app.extract(["alpha"])
            app.pipeline("reranker", "alpha")

        self.assertEqual(calls, [("search", True), ("llm", False)] * 2 + [("search", True)])

    def testRagReranker(self):
        """
        Test a rag pipeline that uses the reranker pipeline as its similarity instance
        """

        app = Application(
            """
            embeddings:
                keyword: true
                content: true
            similarity:
                path: neuml/colbert-bert-tiny
                lateencode: true
            reranker:
            llm:
                path: hf-internal-testing/tiny-random-gpt2
                task: language-generation
            rag:
                path: llm
                similarity: reranker
        """
        )

        self.assertIs(app.pipelines["rag"].similarity, app.pipelines["reranker"])

    def testReindexAutoId(self):
        """
        Rebuilding a content index must not reuse a surviving document's ID
        """

        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                app = Application({"writable": True, "reindex": True, "embeddings": {"keyword": True, "content": True}})
                with app.embeddings:
                    texts = ["alpha", "beta", "gamma"]
                    app.add([{"id": i, "text": text} for i, text in enumerate(texts)] if explicit else texts)
                    app.index()
                    app.delete(["1"])
                    if explicit:
                        self.assertNotIn("autoid", app.embeddings.config)
                    app.reindex({"keyword": True})
                    app.add(["delta"])
                    app.upsert()

                    rows = app.search("select id, text from txtai order by id")
                    self.assertEqual([(row["id"], row["text"]) for row in rows], [("0", "alpha"), ("2", "gamma"), ("3", "delta")])

    def testStream(self):
        """
        Test workflow streams
        """

        app = Application(
            """
            workflow:
                stream:
                    stream:
                        action: testapp.TestStream
                    tasks:
                        - nop
                batchstream:
                    stream:
                        action: testapp.TestStream
                        batch: True
                    tasks:
                        - nop
        """
        )

        def generator():
            yield 10

        # Test single stream
        self.assertEqual(list(app.workflow("stream", [10])), list(range(10)))

        # Test batch stream
        self.assertEqual(list(app.workflow("batchstream", generator())), list(range(10)))

    def testUpsertSearchConcurrency(self):
        """
        Searches and LockedEmbeddings queries must not wait for upsert embedding
        """

        started, proceed = Event(), Event()

        with tempfile.TemporaryDirectory() as directory:
            app = Application(
                {
                    "path": directory,
                    "writable": True,
                    "embeddings": {"path": "neuml/colbert-bert-tiny", "content": True},
                    "rag": {"path": lambda prompts: prompts},
                }
            )

            with app.embeddings:
                encode = app.embeddings.model.encode

                def slowencode(data, category=None):
                    if any("slow-doc" in item for item in data):
                        started.set()
                        self.assertTrue(proceed.wait(5))
                    return encode(data, category)

                # Initial upsert on an empty index
                app.add([{"id": "init", "text": "alpha"}])
                app.upsert()

                with patch.object(app.embeddings.model, "encode", side_effect=slowencode), ThreadPoolExecutor(max_workers=2) as pool:
                    # Start a slow upsert that blocks mid-embedding
                    app.add([{"id": "slow", "text": "slow-doc"}, "gamma"])
                    upsert = pool.submit(app.upsert)
                    self.assertTrue(started.wait(5))

                    # Queue another batch while the first upsert is embedding
                    app.add([{"id": "queued", "text": "queued-doc"}])
                    second = pool.submit(app.upsert)

                    # Searches and RAG LockedEmbeddings searches complete immediately without waiting for embedding
                    self.assertEqual(app.search("alpha")[0]["id"], "init")
                    self.assertEqual(app.batchsearch(["alpha"])[0][0]["id"], "init")
                    self.assertEqual(app.pipelines["rag"].similarity.batchsearch(["alpha"])[0][0]["id"], "init")

                    # Unblock embedding and wait for both serialized upserts to finish
                    proceed.set()
                    upsert.result(timeout=5)
                    second.result(timeout=5)

                # Verify all documents (explicit, auto-id, and queued) are searchable
                self.assertEqual(app.search("slow-doc")[0]["id"], "slow")
                self.assertEqual(app.search("gamma")[0]["text"], "gamma")
                self.assertEqual(app.search("queued-doc")[0]["id"], "queued")

            # Verify persisted index reloads cleanly
            reloaded = Application({"path": directory})
            with reloaded.embeddings:
                self.assertEqual(reloaded.count(), 4)
                self.assertEqual(reloaded.search("slow-doc")[0]["id"], "slow")


class TestPipeline(Pipeline):
    """
    Test pipeline with an application parameter.
    """

    def __init__(self, application):
        self.application = application


class TestStream:
    """
    Test workflow stream
    """

    def __call__(self, arg):
        if isinstance(arg, types.GeneratorType):
            for x in arg:
                yield from range(int(x))
        else:
            yield from range(int(arg))
