"""
Workflow module tests
"""

import contextlib
import copy
import glob
import io
import os
import tempfile
import sys
import threading
import unittest

from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.request import pathname2url

import numpy as np
import torch

from croniter import croniter

from txtai.api import API
from txtai.app import Application
from txtai.embeddings import Documents, Embeddings
from txtai.pipeline.data.urlretrieve import URLRetrieve
from txtai.pipeline import Nop, Segmentation, Summary, Translation, Textractor
from txtai.workflow import (
    Workflow,
    WorkflowFactory,
    TaskFactory,
    Task,
    ConsoleTask,
    ExportTask,
    FileTask,
    ImageTask,
    RagTask,
    RetrieveTask,
    ServiceTask,
    StorageTask,
    StreamTask,
    TemplateTask,
    UrlTask,
    WorkflowTask,
)

# pylint: disable=C0411
from utils import Utils


class TestWorkflow(unittest.TestCase):
    """
    Workflow tests.
    """

    @classmethod
    def setUpClass(cls):
        """
        Initialize test data.
        """

        # Default YAML workflow configuration
        cls.config = """
        # Embeddings index
        writable: true
        embeddings:
            scoring: bm25
            path: google/bert_uncased_L-2_H-128_A-2
            content: true

        # Text segmentation
        segmentation:
            sentences: true

        # Workflow definitions
        workflow:
            index:
                tasks:
                    - action: segmentation
                    - action: index
            search:
                tasks:
                    - search
            transform:
                tasks:
                    - transform
        """

    def testApplicationConfig(self):
        """
        Test that an application can reuse its workflow configuration
        """

        workflow = {
            "tasks": [{"task": "template", "template": "Hi {text}"}, {"action": "nop", "args": []}],
            "stream": {"task": "stream", "action": "nop", "batch": True},
        }
        config = {"workflow": {"test": workflow}}
        expected = copy.deepcopy(config)
        for _ in range(2):
            app = Application(config)
            self.assertEqual(list(app.workflow("test", ["x"])), ["Hi x"])
            self.assertEqual(config, expected)

    def testBaseWorkflow(self):
        """
        Test a basic workflow
        """

        translate = Translation()

        # Workflow that translate text to Spanish
        workflow = Workflow([Task(lambda x: translate(x, "es"))])

        results = list(workflow(["The sky is blue", "Forest through the trees"]))

        self.assertEqual(len(results), 2)

    def testChainWorkflow(self):
        """
        Test a chain of workflows
        """

        workflow1 = Workflow([Task(lambda x: [y * 2 for y in x])])
        workflow2 = Workflow([Task(lambda x: [y - 1 for y in x])], batch=4)

        results = list(workflow2(workflow1([1, 2, 4, 8, 16, 32])))
        self.assertEqual(results, [1, 3, 7, 15, 31, 63])

    def testChunkMapping(self):
        """
        Test chunking a mapping input without attempting slice indexing
        """

        workflow = Workflow([Task(lambda x: [y.upper() for y in x])], batch=2)
        self.assertEqual(list(workflow({"a": 1, "b": 2, "c": 3})), ["A", "B", "C"])

    def testComplexWorkflow(self):
        """
        Test a complex workflow
        """

        textractor = Textractor(paragraphs=True, minlength=150, join=True)
        summary = Summary("t5-small")

        embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2"})
        documents = Documents()

        def index(x):
            documents.add(x)
            return x

        # Extract text and summarize articles
        articles = Workflow([FileTask(textractor), Task(lambda x: summary(x, maxlength=15))])

        # Complex workflow that extracts text, runs summarization then loads into an embeddings index
        tasks = [WorkflowTask(articles, r".\.pdf$"), Task(index, unpack=False)]

        data = ["file://" + Utils.PATH + "/article.pdf", "Workflows can process audio files, documents and snippets"]

        # Convert file paths to data tuples
        data = [(x, element, None) for x, element in enumerate(data)]

        # Execute workflow, discard results as they are streamed
        workflow = Workflow(tasks)
        data = list(workflow(data))

        # Build the embeddings index
        embeddings.index(documents)

        # Cleanup temporary storage
        documents.close()

        # Run search and validate result
        index, _ = embeddings.search("search text", 1)[0]
        self.assertEqual(index, 0)
        self.assertEqual(data[0][1], "txtai builds an AI-powered index over sections")

    def testConcurrentWorkflow(self):
        """
        Test running concurrent task actions
        """

        nop = Nop()

        workflow = Workflow([Task([nop, nop], concurrency="thread")])
        results = list(workflow([2, 4]))
        self.assertEqual(results, [(2, 2), (4, 4)])

        workflow = Workflow([Task([nop, nop], concurrency="process")])
        results = list(workflow([2, 4]))
        self.assertEqual(results, [(2, 2), (4, 4)])

        workflow = Workflow([Task([nop, nop], concurrency="unknown")])
        results = list(workflow([2, 4]))
        self.assertEqual(results, [(2, 2), (4, 4)])

    def testConsoleWorkflow(self):
        """
        Test a console task
        """

        # Excel export
        workflow = Workflow([ConsoleTask()])

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            list(workflow([{"id": 1, "text": "Sentence 1"}, {"id": 2, "text": "Sentence 2"}]))

        self.assertIn("Sentence 2", output.getvalue())

    def testConsoleWorkflowValues(self):
        """
        Test a console task with values that aren't JSON serializable
        """

        workflow = Workflow([ConsoleTask(), Task(lambda x: [np.array([1.5, 2.5]) for _ in x]), ConsoleTask()])

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            results = list(workflow([(1, datetime(2024, 1, 2), None)]))

        # Elements pass through unmodified and are printed
        self.assertEqual(results[0][1].tolist(), [1.5, 2.5])
        self.assertIn("2024-01-02", output.getvalue())
        self.assertIn("[1.5 2.5]", output.getvalue())

    def testEmptyTasksWorkflow(self):
        """
        Test creating and running a workflow with an empty task list
        """

        workflow = Workflow([])
        self.assertEqual(workflow.workers, 1)
        self.assertEqual(list(workflow([1, 2, 3])), [1, 2, 3])

    def testExportWorkflow(self):
        """
        Test an export task
        """

        # Excel export
        path = os.path.join(tempfile.gettempdir(), "export.xlsx")
        workflow = Workflow([ExportTask(output=path)])
        list(workflow([{"id": 1, "text": "Sentence 1"}, {"id": 2, "text": "Sentence 2"}]))
        self.assertGreater(os.path.getsize(path), 0)

        # Export CSV
        path = os.path.join(tempfile.gettempdir(), "export.csv")
        workflow = Workflow([ExportTask(output=path)])
        list(workflow([{"id": 1, "text": "Sentence 1"}, {"id": 2, "text": "Sentence 2"}]))
        self.assertGreater(os.path.getsize(path), 0)

        # Export CSV with timestamp
        path = os.path.join(tempfile.gettempdir(), "export-timestamp.csv")
        workflow = Workflow([ExportTask(output=path, timestamp=True)])
        list(workflow([{"id": 1, "text": "Sentence 1"}, {"id": 2, "text": "Sentence 2"}]))

        # Find timestamped file and ensure it has data
        path = glob.glob(os.path.join(tempfile.gettempdir(), "export-timestamp*.csv"))[0]
        self.assertGreater(os.path.getsize(path), 0)

    def testExportWorkflowBatches(self):
        """
        Test an export task with multiple batches
        """

        path = os.path.join(tempfile.gettempdir(), "export-batches.csv")

        # Track initialize action calls
        runs = []
        workflow = Workflow([ExportTask(output=path, initialize=lambda: runs.append(1))], batch=2)

        # All batches are exported
        list(workflow([{"id": x, "text": f"Sentence {x}"} for x in range(5)]))
        with open(path, encoding="utf-8") as f:
            self.assertEqual(len(f.readlines()), 6)

        # Each workflow run starts a new export
        list(workflow([{"id": x, "text": f"Sentence {x}"} for x in range(3)]))
        with open(path, encoding="utf-8") as f:
            self.assertEqual(len(f.readlines()), 4)

        # Initialize action runs once per workflow run
        self.assertEqual(len(runs), 2)

    def testExtractWorkflow(self):
        """
        Test column extraction tasks
        """

        workflow = Workflow([Task(lambda x: x, unpack=False, column=0)], batch=1)

        results = list(workflow([(0, 1)]))
        self.assertEqual(results[0], 0)

        results = list(workflow([(0, (1, 2), None)]))
        self.assertEqual(results[0], (0, 1, None))

        results = list(workflow([1]))
        self.assertEqual(results[0], 1)

    def testFactoryConfig(self):
        """
        Test that factories preserve task, argument and stream configuration
        """

        def action(values, suffix):
            return [value + suffix for value in values]

        args = ["!"]
        task = {"action": action, "args": args}
        config = {"tasks": [dict(task, task="")], "stream": {"task": "stream", "action": iter, "batch": True}}
        expected = copy.deepcopy(config)
        for _ in range(2):
            self.assertEqual(TaskFactory.create(task, "")(["x"]), ["x!"])
            self.assertIs(task["action"], action)
            self.assertIs(task["args"], args)
            self.assertEqual(list(WorkflowFactory.create(config, "test")(["x"])), ["x!"])
            self.assertEqual(config, expected)

    def testFileURIWorkflow(self):
        """
        Test encoded file URIs and plain paths with literal percent sequences
        """

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes %20 #1.txt"
            path.write_text("research note", encoding="utf-8")

            workflow = Workflow([FileTask(lambda paths: [Path(p).read_text(encoding="utf-8") for p in paths])])
            uri = path.as_uri()
            upper = "FILE://" + uri[len("file://") :]
            mixed = "File://" + uri[len("file://") :]
            self.assertEqual(list(workflow([str(path), uri, upper, mixed])), ["research note"] * 4)

    def testFileWorkflow(self):
        """
        Test a file task
        """

        with tempfile.NamedTemporaryFile() as temp:
            # String and non-string elements
            inputs = [temp.name, "http://example.com", 5, None, "no match here"]

            workflow = Workflow([FileTask()])
            results = list(workflow(inputs))
            self.assertEqual(results, inputs)

    def testFilteredPackingResults(self):
        """
        Test selected, one-to-many and unmerged outputs keep input order and metadata
        """

        inputs = [(["first"], "keep a", "tag"), (["skip"], "skip", "tag"), (["last"], "keep b", "tag")]
        task = Task(lambda values: [[value.upper(), None] for value in values], select="keep")
        self.assertEqual(
            task(inputs),
            [(["first"], "KEEP A", "tag"), (["first"], None, "tag"), inputs[1], (["last"], "KEEP B", "tag"), (["last"], None, "tag")],
        )

        task = Task([lambda values: [value.upper() for value in values], list], select="keep", merge=None)
        self.assertEqual(task(inputs), [[(["first"], "KEEP A", "tag"), inputs[1], (["last"], "KEEP B", "tag")], inputs])

        # Repeated process positions continue to select the first corresponding result.
        self.assertEqual(Task().filteredpack(["first", "second", "last"], [(0, "a"), (1, "skip"), (2, "b")], [0, 0, 2]), ["first", "skip", "last"])

        # None action results and unselected inputs remain in the Workflow's output.
        workflow = Workflow([Task(lambda values: [None for _ in values], select="keep")])
        self.assertEqual(list(workflow(["keep", "skip"])), [None, "skip"])

    def testFilteredPackingScales(self):
        """
        Test that packing a batch does not repeatedly compare all process positions
        """

        class Position(int):
            """Integer position that counts equality comparisons."""

            comparisons = 0
            __hash__ = int.__hash__

            def __eq__(self, other):
                Position.comparisons += 1
                return super().__eq__(other)

        positions = [Position(index) for index in range(128)]
        results = [str(index) for index in positions]
        indexed = list(zip(positions, results))

        self.assertEqual(Task().filteredpack(results, indexed, positions), results)
        self.assertLessEqual(Position.comparisons, len(positions) * 2)

    def testFinalizeOnEarlyExitAndError(self):
        """
        Test that task finalizers run on early generator exit and task errors
        """

        events = []

        # Early exit via generator close
        task = Task(
            lambda x: [y * 2 for y in x],
            initialize=lambda: events.append("init"),
            finalize=lambda: events.append("finalize"),
        )
        workflow = Workflow([task], batch=1)
        gen = workflow([1, 2, 3])
        self.assertEqual(next(gen), 2)
        gen.close()
        self.assertEqual(events, ["init", "finalize"])

        # Task raising an exception
        events.clear()

        def fail(_):
            raise RuntimeError("boom")

        failing = Task(
            fail,
            initialize=lambda: events.append("init"),
            finalize=lambda: events.append("finalize"),
        )
        workflow = Workflow([failing])
        with self.assertRaises(RuntimeError):
            list(workflow([1]))
        self.assertEqual(events, ["init", "finalize"])

    def testImageWorkflow(self):
        """
        Test an image task
        """

        workflow = Workflow([ImageTask()])

        results = list(workflow([Utils.PATH + "/books.jpg"]))

        self.assertEqual(results[0].size, (1024, 682))

    def testImageWorkflowExtension(self):
        """
        Process file URIs with percent-encoded image extensions
        """

        path = Path(Utils.PATH) / "books.jpg"
        uri = path.resolve().as_uri()
        encoded = uri[:-4] + "%2Ejpg"
        workflow = Workflow([ImageTask()])

        results = list(workflow([str(path), uri, encoded]))
        for result in results:
            try:
                self.assertFalse(isinstance(result, str))
                self.assertEqual(result.size, (1024, 682))
            finally:
                if not isinstance(result, str):
                    result.close()

    def testInvalidWorkflow(self):
        """
        Test task with invalid parameters
        """

        with self.assertRaises(TypeError):
            Task(invalid=True)

    def testIteratorActions(self):
        """
        Test multi-action tasks reject iterators without consuming inputs or running actions
        """

        for merge, generator in product(["hstack", "vstack", "concat", None], [False, True]):
            with self.subTest(merge=merge, generator=generator):
                elements = (x for x in [1, 2]) if generator else iter([1, 2])
                calls = []
                task = Task([lambda values, calls=calls: calls.append(True) or list(values)] * 2, merge=merge)
                with self.assertRaisesRegex(ValueError, "Iterator inputs are not supported for multi-action tasks"):
                    task(elements)
                self.assertEqual(calls, [])
                self.assertEqual(list(elements), [1, 2])

    def testIteratorColumns(self):
        """
        Test iterators are rejected before extracting per-action columns
        """

        elements = iter([(1, 10), (2, 20)])
        task = Task([list, list], column={0: 0, 1: 1}, unpack=False)
        with self.assertRaisesRegex(ValueError, "Iterator inputs are not supported for multi-action tasks"):
            task(elements)
        self.assertEqual(list(elements), [(1, 10), (2, 20)])

    def testIteratorOutputs(self):
        """
        Test workflow with an action that returns an iterator
        """

        workflow = Workflow([Task(lambda x: map(str.upper, x))])
        self.assertEqual(list(workflow(["hi", "bye"])), ["HI", "BYE"])

    def testIteratorSingleAction(self):
        """
        Test single-action and no-action tasks retain lazy iterator inputs
        """

        elements = iter([1, 2, 3])
        self.assertIs(Task()(elements), elements)
        self.assertEqual(Task(lambda values: [next(values)])(elements), [1])
        self.assertEqual(list(elements), [2, 3])

    def testIteratorWorkflowBatches(self):
        """
        Test workflow-level iterators remain supported through bounded batches
        """

        for concurrency in [None, "thread", "process"]:
            with self.subTest(concurrency=concurrency):
                workflow = Workflow([Task([Nop(), Nop()], concurrency=concurrency)], batch=2)
                self.assertEqual(list(workflow(iter([1, 2, 3]))), [(1, 1), (2, 2), (3, 3)])

    def testMergeUnbalancedWorkflow(self):
        """
        Test merge tasks with unbalanced outputs (i.e. one action produce more output than another for same input)
        """

        nop = Nop()
        segment1 = Segmentation(sentences=True)

        task = Task([nop, segment1])

        # Test hstack
        workflow = Workflow([task])
        results = list(workflow(["This is a test sentence. And another sentence to split."]))
        self.assertEqual(
            results, [("This is a test sentence. And another sentence to split.", ["This is a test sentence.", "And another sentence to split."])]
        )

        # Test vstack
        task.merge = "vstack"
        workflow = Workflow([task])
        results = list(workflow(["This is a test sentence. And another sentence to split."]))
        self.assertEqual(
            results, ["This is a test sentence. And another sentence to split.", "This is a test sentence.", "And another sentence to split."]
        )

    def testMergeWorkflow(self):
        """
        Test merge tasks
        """

        task = Task([lambda x: [pow(y, 2) for y in x], lambda x: [pow(y, 3) for y in x]], merge="hstack")

        # Test hstack (column-wise) merge
        workflow = Workflow([task])
        results = list(workflow([2, 4]))
        self.assertEqual(results, [(4, 8), (16, 64)])

        # Test vstack (row-wise) merge
        task.merge = "vstack"
        results = list(workflow([2, 4]))
        self.assertEqual(results, [4, 8, 16, 64])

        # Test concat (values joined into single string) merge
        task.merge = "concat"
        results = list(workflow([2, 4]))
        self.assertEqual(results, ["4. 8", "16. 64"])

        # Test no merge
        task.merge = None
        results = list(workflow([2, 4, 6]))
        self.assertEqual(results, [[4, 16, 36], [8, 64, 216]])

        # Test generated (id, data, tag) tuples are properly returned
        workflow = Workflow([Task(lambda x: [(0, y, None) for y in x])])
        results = list(workflow([(1, "text", "tags")]))
        self.assertEqual(results[0], (0, "text", None))

        # Test no merge with a single-action task
        task = Task(lambda x: [pow(y, 2) for y in x], merge=None)
        workflow = Workflow([task])
        results = list(workflow([2, 4, 6]))
        self.assertEqual(results, [4, 16, 36])

    def testMergeWorkflowFalsyValues(self):
        """
        Test concat merge with falsy values
        """

        # A 0 is real data, the Tabular pipeline keeps it (see #1207), concat merge should too
        task = Task([lambda x: [0, 5], lambda x: ["Widget", "Gadget"]], merge="concat")
        results = list(task([1, 2]))
        self.assertEqual(results, ["0. Widget", "5. Gadget"])

        # False is likewise real data
        task = Task([lambda x: [False, True], lambda x: ["Widget", "Gadget"]], merge="concat")
        results = list(task([1, 2]))
        self.assertEqual(results, ["False. Widget", "True. Gadget"])

        # None and empty values stay excluded, they add nothing but a separator
        task = Task([lambda x: [None, ""], lambda x: ["Widget", "Gadget"]], merge="concat")
        results = list(task([1, 2]))
        self.assertEqual(results, ["Widget", "Gadget"])

    def testMergeWorkflowNumpy(self):
        """
        Test concat merge with NumPy array outputs
        """

        task = Task([lambda x: [np.array([1, 2]), np.array([3, 4])], lambda x: ["Widget", "Gadget"]], merge="concat")
        results = list(task([1, 2]))
        self.assertEqual(results, ["[1 2]. Widget", "[3 4]. Gadget"])

    def testNumpyListWorkflow(self):
        """
        Test a vstack merge of numpy and torch action outputs with list inputs
        """

        # pylint: disable=E1101
        for function in [lambda x, y: np.power(np.array(x), y), lambda x, y: torch.pow(torch.tensor(x), y)]:
            task = Task([lambda x, f=function: f(x, 2), lambda x, f=function: f(x, 3)], merge="vstack")
            results = list(Workflow([task])([2, 4]))
            self.assertEqual([int(x) for x in results], [4, 8, 16, 64])

    def testNumpyWorkflow(self):
        """
        Test a numpy workflow
        """

        task = Task([lambda x: np.power(x, 2), lambda x: np.power(x, 3)], merge="hstack")

        # Test hstack (column-wise) merge
        workflow = Workflow([task])
        results = list(workflow(np.array([2, 4])))
        self.assertTrue(np.array_equal(np.array(results), np.array([[4, 8], [16, 64]])))

        # Test vstack (row-wise) merge
        task.merge = "vstack"
        results = list(workflow(np.array([2, 4])))
        self.assertEqual(results, [4, 8, 16, 64])

        # Test no merge
        task.merge = None
        results = list(workflow(np.array([2, 4, 6])))
        self.assertTrue(np.array_equal(np.array(results), np.array([[4, 16, 36], [8, 64, 216]])))

    def testRetrieveLocalFilenames(self):
        """
        Test that local filenames are preserved instead of parsed as URLs
        """

        with tempfile.TemporaryDirectory(dir=".") as directory:
            directory = os.path.relpath(directory)
            names = ["report#1.txt", "report#2.txt", "report;1.txt", "plain.txt"]
            paths = [os.path.join(directory, name) for name in names]
            for path, name in zip(paths, names):
                with open(path, "w", encoding="utf-8") as output:
                    output.write(name)

            for flatten, prefix, safeopen in product((True, False), ("", "file://"), (False, directory)):
                with self.subTest(flatten=flatten, prefix=prefix, safeopen=safeopen):
                    task = RetrieveTask(directory=os.path.join(directory, "output"), flatten=flatten, safeopen=safeopen)
                    inputs = [prefix + pathname2url(path) if prefix else path for path in paths]
                    results = list(Workflow([task])(inputs))

                    self.assertEqual([os.path.basename(path) for path in results], names)
                    for path, name in zip(results, names):
                        with open(path, encoding="utf-8") as result:
                            self.assertEqual(result.read(), name)

    def testRetrieveMixedWorkflow(self):
        """
        Test that inline documents pass through alongside a retrieved file
        """

        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "document.txt"
            file.write_text("Local document", encoding="utf-8")
            output = Path(directory) / "output"
            document = {"text": "Inline document"}
            tagged = ("id", {"text": "Tagged inline document"}, "tag")
            workflow = Workflow([RetrieveTask(directory=output)])

            results = list(workflow([str(file), document, tagged]))

            retrieved = output / file.name
            self.assertEqual(results, [str(retrieved), document, tagged])
            self.assertEqual(retrieved.read_text(encoding="utf-8"), "Local document")

    def testRetrieveWorkflow(self):
        """
        Test a retrieve task
        """

        # Test retrieve with generated temporary directory
        workflow = Workflow([RetrieveTask()])
        results = list(workflow(["file://" + Utils.PATH + "/books.jpg"]))
        self.assertTrue(results[0].endswith("books.jpg"))

        # Test retrieve with specified temporary directory
        workflow = Workflow([RetrieveTask(directory=os.path.join(tempfile.gettempdir(), "retrieve"))])
        results = list(workflow(["file://" + Utils.PATH + "/books.jpg"]))
        self.assertTrue(results[0].endswith("books.jpg"))

        # Test with directory structures
        workflow = Workflow([RetrieveTask(flatten=False)])
        results = list(workflow(["file://" + Utils.PATH + "/books.jpg"]))
        self.assertTrue(results[0].endswith("books.jpg") and "txtai" in results[0])

        # A URL with no filename must still write to a file, not to the output directory
        with patch.object(URLRetrieve, "__call__", return_value=b"data"):
            with tempfile.TemporaryDirectory() as directory:
                path = RetrieveTask(directory=directory).prepare("https://example.com/")
                self.assertTrue(os.path.isfile(path))
                with open(path, "rb") as handle:
                    self.assertEqual(handle.read(), b"data")

                # Distinct bare host URLs must not resolve to the same file
                first = RetrieveTask(directory=directory).prepare("https://a.example.com/")
                second = RetrieveTask(directory=directory).prepare("https://b.example.com/")
                self.assertNotEqual(first, second)
                self.assertTrue(first.endswith("a.example.com"))
                self.assertTrue(second.endswith("b.example.com"))

                # Same for a URL with no path when the directory structure is kept
                path = RetrieveTask(directory=directory, flatten=False).prepare("https://c.example.com/")
                self.assertTrue(os.path.isfile(path))
                self.assertTrue(path.endswith("c.example.com"))

    def testScheduleConcurrentWorkflows(self):
        """
        Test that every scheduled workflow runs when there are more schedules than CPUs
        """

        barrier, results = threading.Barrier(3, timeout=5), []

        def run(**kwargs):
            # Each schedule waits until all schedules are running
            barrier.wait()
            results.append(kwargs["elements"])

        cron = {"cron": "* * * * * *", "iterations": 1}
        config = {"workflow": {name: {"schedule": {**cron, "elements": [name]}, "tasks": ["nop"]} for name in ["a", "b", "c"]}}

        with patch("os.cpu_count", return_value=1), patch("txtai.workflow.base.Workflow.schedule", side_effect=run):
            app = Application(config)
            app.wait()

        self.assertEqual(sorted(results), [["a"], ["b"], ["c"]])

    def testScheduleElapsedWorkflow(self):
        """
        Test that an elapsed cron deadline still runs its scheduled task
        """

        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        executed = []
        workflow = Workflow([Task(action=executed.append)])

        with patch("txtai.workflow.base.croniter", return_value=croniter("* * * * * *", start)):
            with patch("txtai.workflow.base.time.time", return_value=start.timestamp() + 1.01):
                workflow.schedule("* * * * * *", ["test"], 1)

        self.assertEqual(executed, [["test"]])

    def testScheduleErrorWorkflow(self):
        """
        Test workflow schedules with errors
        """

        def action(elements):
            raise FileNotFoundError

        # Test workflow proceeds after exception raised
        with self.assertLogs() as logs:
            workflow = Workflow([Task(action=action)])
            workflow.schedule("* * * * * *", ["test"], 1)

        self.assertIn("FileNotFoundError", " ".join(logs.output))

    def testScheduleFailedWorkflow(self):
        """
        Test that scheduler errors are logged
        """

        config = {"workflow": {"a": {"schedule": {"cron": "* * * * * *", "elements": ["a"], "iterations": 1}, "tasks": ["nop"]}}}

        with self.assertLogs("txtai.app.base", level="ERROR") as logs:
            with patch("txtai.workflow.base.CRONITER", False):
                app = Application(config)
                app.wait()

        self.assertIn("ImportError", " ".join(logs.output))

    def testScheduleWorkflow(self):
        """
        Test workflow schedules
        """

        # Test workflow schedule with Python
        workflow = Workflow([Task()])
        workflow.schedule("* * * * * *", ["test"], 1)
        self.assertEqual(len(workflow.tasks), 1)

        # Test workflow schedule with YAML
        workflow = """
        segmentation:
            sentences: true
        workflow:
            segment:
                schedule:
                    cron: '* * * * * *'
                    elements:
                        - a sentence to segment
                    iterations: 1
                tasks:
                    - action: segmentation
                      task: console
        """

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            app = API(workflow)
            app.wait()

        self.assertIn("a sentence to segment", output.getvalue())

    def testSelectCase(self):
        """
        Test select patterns match case insensitively
        """

        task = Task(lambda values: [value.upper() for value in values], select=r"\.WAV$")
        self.assertEqual(task(["a.wav", "b.WAV", "c.txt"]), ["A.WAV", "B.WAV", "c.txt"])

        task = Task(lambda values: [value.upper() for value in values], select=r"\.wav$")
        self.assertEqual(task(["a.wav", "b.WAV", "c.txt"]), ["A.WAV", "B.WAV", "c.txt"])

    def testServiceFilteredBatch(self):
        """
        Test that filtered batches only send matching inputs
        """

        task = ServiceTask(url="http://example", select=r"\.pdf$")

        response = Mock()
        response.content = b'["processed"]'
        response.headers = {"Content-Type": "application/json"}
        response.json.return_value = ["processed"]

        with patch("txtai.workflow.task.service.requests.post", return_value=response) as post:
            self.assertEqual(task(["notes.txt"]), ["notes.txt"])
            post.assert_not_called()

            self.assertEqual(task(["notes.txt", "report.pdf"]), ["notes.txt", "processed"])
            post.assert_called_once_with("http://example", json=["report.pdf"], timeout=30)

    def testServiceParamsFalsy(self):
        """
        Test ServiceTask preserves explicit falsy values and only replaces placeholders
        """

        response = Mock()
        response.content = b"{}"
        response.headers = {"Content-Type": "application/json"}
        response.json.return_value = {}

        params = {"limit": 0, "stream": False, "text": None, "query": ""}
        task = ServiceTask(url="http://example", method="post", params=params)

        with patch("txtai.workflow.task.service.requests.post", return_value=response) as post:
            task.request("value")

        self.assertEqual(post.call_args.kwargs["json"], {"limit": 0, "stream": False, "text": "value", "query": "value"})
        self.assertEqual(params, {"limit": 0, "stream": False, "text": None, "query": ""})

    def testStorageMixedWorkflow(self):
        """
        Test that inline documents pass through alongside files from a storage URL
        """

        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "document.txt"
            file.write_text("Stored document", encoding="utf-8")
            document = {"text": "Inline document"}
            tagged = ("id", {"text": "Tagged inline document"}, "tag")
            workflow = Workflow([StorageTask()])

            results = list(workflow([document, "local://" + directory, tagged]))

            self.assertEqual(results, [document, str(file), tagged])

    def testStorageTaggedWorkflow(self):
        """
        Test a storage task with tagged (id, data, tag) inputs (#1328)
        """

        task = StorageTask()

        # matches() accepts untagged and tagged storage urls
        self.assertIsNotNone(task.matches("local://" + Utils.PATH))
        self.assertIsNotNone(task.matches(("id", "local://" + Utils.PATH, "tag")))
        self.assertIsNone(task.matches("test string"))

        workflow = Workflow([StorageTask()])

        # Tagged inputs list the container and re-tag each file with the input (id, tag)
        url = "local://" + Utils.PATH
        results = list(workflow([("id", url, "tag")]))
        self.assertEqual(len(results), 21)
        for result in results:
            self.assertEqual(len(result), 3)
            self.assertEqual(result[0], "id")
            # normpath: libcloud joins listing paths with os.path.join, which uses
            # backslashes on Windows while Utils.PATH uses forward slashes
            self.assertTrue(os.path.normpath(result[1]).startswith(os.path.normpath(Utils.PATH)))
            self.assertEqual(result[2], "tag")

        # Non-storage inputs pass through unmodified
        results = list(workflow([("id2", "test string", "tag2")]))
        self.assertEqual(results, [("id2", "test string", "tag2")])

    def testStorageWorkflow(self):
        """
        Test a storage task
        """

        workflow = Workflow([StorageTask()])

        results = list(workflow(["local://" + Utils.PATH, "test string"]))

        self.assertEqual(len(results), 22)

    def testStreamIteratorMultiAction(self):
        """
        Test streamed inputs fail before downstream multi-action stream tasks run
        """

        workflow = Workflow([StreamTask(lambda value: iter([value])), StreamTask([lambda value: iter([value])] * 2)])
        with self.assertRaisesRegex(ValueError, "Iterator inputs are not supported for multi-action tasks"):
            list(workflow([1, 2]))

    def testStreamMultiActionWorkflow(self):
        """
        Test streamed inputs fail before downstream sequential or concurrent actions run
        """

        for concurrency in [None, "thread", "process"]:
            with self.subTest(concurrency=concurrency):
                workflow = Workflow([StreamTask(lambda value: iter([value])), Task([Nop(), Nop()], concurrency=concurrency)], batch=2)
                with self.assertRaisesRegex(ValueError, "Iterator inputs are not supported for multi-action tasks"):
                    list(workflow([1, 2, 3]))

    def testTemplateInput(self):
        """
        Test template task input
        """

        workflow = Workflow([TemplateTask(template="This is a {text}")])

        # Test with string inputs
        results = list(workflow(["prompt"]))
        self.assertEqual(results[0], "This is a prompt")

        # Test with dict inputs
        results = list(workflow([{"text": "prompt"}]))
        self.assertEqual(results[0], "This is a prompt")

        # Test with tuple inputs
        workflow = Workflow([TemplateTask(template="This is a {arg0}", unpack=False)])
        results = list(workflow([("prompt",)]))
        self.assertEqual(results[0], "This is a prompt")

        # Test invalid inputs
        with self.assertRaises(KeyError):
            workflow = Workflow([TemplateTask(template="No variables")])
            results = list(workflow([{"unused": "prompt"}]))

        # Test no template
        workflow = Workflow([TemplateTask()])
        results = list(workflow(["prompt"]))
        self.assertEqual(results[0], "prompt")

    def testTemplateRag(self):
        """
        Test rag template task
        """

        # Test outputs
        workflow = Workflow([RagTask(template="This is a {text}")])
        results = list(workflow(["prompt"]))
        self.assertEqual(results[0], {"query": "prompt", "question": "This is a prompt"})

        # Test partial outputs
        workflow = Workflow([RagTask(template="This is a {text}")])
        results = list(workflow([{"query": "query", "question": "prompt"}]))
        self.assertEqual(results[0], {"query": "query", "question": "This is a prompt"})

        # Test additional template parameters
        workflow = Workflow([RagTask(template="This is a {text} with another {param}")])
        results = list(workflow([{"query": "query", "question": "prompt", "param": "value"}]))
        self.assertEqual(results[0], {"query": "query", "question": "This is a prompt with another value", "param": "value"})

    def testTemplateRagRepeatedInput(self):
        """
        Test that repeated input references are formatted independently across batches
        """

        for batch in (1, 2):
            with self.subTest(batch=batch):
                workflow = Workflow([RagTask(template="This is a {text}")], batch=batch)
                request = {"query": "query", "question": "prompt"}
                original = dict(request)
                expected = {"query": "query", "question": "This is a prompt"}

                results = list(workflow([request, request]))
                self.assertEqual(results, [expected, expected])
                self.assertEqual(request, original)
                self.assertIsNot(results[0], results[1])

    def testTemplateRagReusableInput(self):
        """
        Test that rag template inputs can be reused without changing earlier results
        """

        workflow = Workflow([RagTask(template="This is a {text} with another {param}")])
        for packed in (False, True):
            with self.subTest(packed=packed):
                request = {"query": "query", "question": "prompt", "param": "value"}
                original = dict(request)
                expected = {"query": "query", "question": "This is a prompt with another value", "param": "value"}
                inputs = [("id", request, "tag")] if packed else [request]
                expected = [("id", expected, "tag")] if packed else [expected]

                first = list(workflow(inputs))
                self.assertEqual(first, expected)
                self.assertEqual(request, original)

                second = list(workflow(inputs))
                self.assertEqual(second, expected)
                self.assertEqual(first, expected)
                self.assertEqual(request, original)
                self.assertIsNot(first[0][1] if packed else first[0], request)

    def testTemplateRules(self):
        """
        Test template task rules
        """

        # Test rule applied
        workflow = Workflow([TemplateTask(template="This is a {text}", rules={"text": "Test skip"})])
        results = list(workflow([{"text": "Test skip"}]))
        self.assertEqual(results[0], "Test skip")

        # Test rule not applied
        results = list(workflow([{"text": "prompt"}]))
        self.assertEqual(results[0], "This is a prompt")

        # Test rule key missing from element
        workflow = Workflow([TemplateTask(template="This is a {text}", rules={"category": "skip"})])
        results = list(workflow([{"text": "prompt"}]))
        self.assertEqual(results[0], "This is a prompt")

    def testTemplateRulesFalsy(self):
        """
        Test that falsy rule matches bypass template formatting
        """

        for value in ("", 0, False):
            with self.subTest(value=value):
                workflow = Workflow([TemplateTask(template="This is a {text}", rules={"text": value})])
                results = list(workflow([{"text": value}, {"text": "prompt"}]))
                self.assertEqual(results, [value, "This is a prompt"])
                self.assertIs(type(results[0]), type(value))

    def testTemplateRulesMissingField(self):
        """
        Test that a falsy rule match does not require template fields
        """

        workflow = Workflow([TemplateTask(template="This is a {text}", rules={"status": ""})])
        self.assertEqual(list(workflow([{"status": ""}])), [""])

    def testTensorTransformWorkflow(self):
        """
        Test a tensor workflow with list transformations
        """

        # Test one-one list transformation
        task = Task(lambda x: x.tolist())
        workflow = Workflow([task])
        results = list(workflow(np.array([2])))
        self.assertEqual(results, [2])

        # Test one-many list transformation
        task = Task(lambda x: [x.tolist() * 2])
        workflow = Workflow([task])
        results = list(workflow(np.array([2])))
        self.assertEqual(results, [2, 2])

    def testTorchWorkflow(self):
        """
        Test a torch workflow
        """

        # pylint: disable=E1101,E1102
        task = Task([lambda x: torch.pow(x, 2), lambda x: torch.pow(x, 3)], merge="hstack")

        # Test hstack (column-wise) merge
        workflow = Workflow([task])
        results = np.array([x.numpy() for x in workflow(torch.tensor([2, 4]))])
        self.assertTrue(np.array_equal(results, np.array([[4, 8], [16, 64]])))

        # Test vstack (row-wise) merge
        task.merge = "vstack"
        results = list(workflow(torch.tensor([2, 4])))
        self.assertEqual(results, [4, 8, 16, 64])

        # Test no merge
        task.merge = None
        results = np.array([x.numpy() for x in workflow(torch.tensor([2, 4, 6]))])
        self.assertTrue(np.array_equal(np.array(results), np.array([[4, 16, 36], [8, 64, 216]])))

    def testTupleWorkflow(self):
        """
        Test tuple inputs are filtered and unpacked the same as list inputs
        """

        workflow = Workflow([Task(lambda values: [value.upper() for value in values], select="a")])
        self.assertEqual(list(workflow(("abc", "xyz"))), ["ABC", "xyz"])
        self.assertEqual(list(workflow(((1, "abc", None), (2, "xyz", None)))), [(1, "ABC", None), (2, "xyz", None)])

    def testUrlWorkflow(self):
        """
        Test a url task
        """

        # Test url task
        workflow = Workflow([UrlTask()])
        results = list(workflow(["file://" + Utils.PATH + "/books.jpg"]))
        self.assertTrue(results[0].endswith("books.jpg"))

    def testYamlError(self):
        """
        Test reading a YAML workflow with errors
        """

        # Read from string
        config = """
        # Workflow definitions
        workflow:
            error:
                tasks:
                    - action: error
        """

        with self.assertRaises(KeyError):
            API(config)

    def testYamlFunctionWorkflow(self):
        """
        Test YAML workflow with a function action
        """

        # Create function and add to module
        def action(elements):
            return [x * 2 for x in elements]

        sys.modules[__name__].action = action

        workflow = """
        workflow:
            run:
                tasks:
                    - testworkflow.action
        """

        app = API(workflow)
        self.assertEqual(list(app.workflow("run", [1, 2])), [2, 4])

    def testYamlIndexWorkflow(self):
        """
        Test reading a YAML index workflow in Python
        """

        app = API(self.config)
        self.assertEqual(
            list(app.workflow("index", ["This is a test sentence. And another sentence to split."])),
            ["This is a test sentence.", "And another sentence to split."],
        )

        # Read from file
        path = os.path.join(tempfile.gettempdir(), "workflow.yml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.config)

        app = API(path)
        self.assertEqual(
            list(app.workflow("index", ["This is a test sentence. And another sentence to split."])),
            ["This is a test sentence.", "And another sentence to split."],
        )

        # Read from YAML object
        app = API(API.read(self.config))
        self.assertEqual(
            list(app.workflow("index", ["This is a test sentence. And another sentence to split."])),
            ["This is a test sentence.", "And another sentence to split."],
        )

    def testYamlSearchWorkflow(self):
        """
        Test reading a YAML search workflow in Python
        """

        # Test search
        app = API(self.config)
        list(app.workflow("index", ["This is a test sentence. And another sentence to split."]))
        self.assertEqual(
            list(app.workflow("search", ["another"]))[0]["text"],
            "And another sentence to split.",
        )

    def testYamlTransformWorkflow(self):
        """
        Test reading a YAML transform workflow in Python
        """

        # Test search
        app = API(self.config)
        self.assertEqual(len(list(app.workflow("transform", ["text"]))[0]), 128)

    def testYamlWorkflowTask(self):
        """
        Test YAML workflow with a workflow task
        """

        # Create function and add to module
        def action(elements):
            return [x * 2 for x in elements]

        sys.modules[__name__].action = action

        workflow = """
        workflow:
            run:
                tasks:
                    - testworkflow.action
            flow:
                tasks:
                    - run
        """

        app = API(workflow)
        self.assertEqual(list(app.workflow("flow", [1, 2])), [2, 4])
