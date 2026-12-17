"""
Cloud module tests
"""

import os
import tempfile
import time
import unittest

from unittest.mock import Mock, patch

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError, RevisionNotFoundError
from txtai.cloud import Cloud, HuggingFaceHub, ObjectStorage
from txtai.embeddings import Embeddings


class TestCloud(unittest.TestCase):
    """
    Cloud tests.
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

        # Create embeddings model, backed by sentence-transformers & transformers
        cls.embeddings = Embeddings({"format": "json", "path": "sentence-transformers/nli-mpnet-base-v2", "content": True})

    @classmethod
    def tearDownClass(cls):
        """
        Cleanup data.
        """

        if cls.embeddings:
            cls.embeddings.close()

    def testCustom(self):
        """
        Test custom provider
        """

        # pylint: disable=E1120
        self.runHub("txtai.cloud.HuggingFaceHub")

    def testHub(self):
        """
        Test huggingface-hub integration
        """

        # pylint: disable=E1120
        self.runHub("huggingface-hub")

    @patch("huggingface_hub.model_info")
    @patch("huggingface_hub.get_hf_file_metadata")
    def testHubMissing(self, metadata, info):
        """
        Test huggingface-hub exists with a missing file or revision
        """

        metadata.side_effect = EntryNotFoundError("missing file")
        info.side_effect = RevisionNotFoundError("missing revision", response=Mock())

        cloud = HuggingFaceHub({"container": "neuml/txtai-intro", "revision": "missing"})
        self.assertFalse(cloud.exists("index.tar.gz"))
        self.assertFalse(cloud.exists())

    @patch("huggingface_hub.hf_hub_download")
    @patch("huggingface_hub.upload_file")
    @patch("huggingface_hub.create_repo")
    def testHubNested(self, create, upload, download):
        """
        Test huggingface-hub uploads files in subdirectories with their relative paths
        """

        with tempfile.TemporaryDirectory() as directory:
            # Attributes file with index files already tracked
            attributes = os.path.join(directory, ".gitattributes")
            with open(attributes, "w", encoding="utf-8") as f:
                f.write("embeddings filter=lfs diff=lfs merge=lfs -text\n")

            create.return_value = None
            download.return_value = attributes

            # Create index directory with a subindex
            path = os.path.join(directory, "index")
            os.makedirs(os.path.join(path, "indexes", "keyword"))
            for name in ["config.json", os.path.join("indexes", "keyword", "config.json")]:
                with open(os.path.join(path, name), "w", encoding="utf-8") as f:
                    f.write("{}")

            HuggingFaceHub({"container": "neuml/test"}).save(path)

            paths = sorted(args.kwargs["path_in_repo"] for args in upload.call_args_list)
            self.assertEqual(paths, ["config.json", "indexes/keyword/config.json"])

    @patch("huggingface_hub.hf_hub_download")
    @patch("huggingface_hub.upload_file")
    @patch("huggingface_hub.create_repo")
    def testHubRevision(self, _, upload, download):
        """
        Test huggingface-hub lfs-tracking uses the configured revision
        """

        with tempfile.TemporaryDirectory() as directory:
            attributes = os.path.join(directory, ".gitattributes")
            with open(attributes, "w", encoding="utf-8") as f:
                f.write("*.bin filter=lfs diff=lfs merge=lfs -text\n")

            download.return_value = attributes

            HuggingFaceHub({"container": "neuml/txtai-intro", "revision": "dev"}).save(attributes)

            # Read and update .gitattributes on the configured revision
            self.assertEqual(download.call_args.kwargs.get("revision"), "dev")
            for call in upload.call_args_list:
                self.assertEqual(call.kwargs.get("revision"), "dev")

    def testInvalidLoadPaths(self):
        """
        Test invalid object destinations before filesystem changes
        """

        with tempfile.TemporaryDirectory() as directory:
            cloud = ObjectStorage({"provider": "local", "container": "test", "key": directory})
            cloud.client = Mock()
            obj = Mock()
            cloud.client.get_container.return_value.list_objects.return_value = [obj]
            path = os.path.join(directory, "output")
            os.makedirs(os.path.join(path, "nested"))

            for name in ["../other/file", os.path.join(directory, "other", "file"), "../output-other/file", ".", "nested"]:
                with self.subTest(name=name), patch("txtai.cloud.storage.os.makedirs") as makedirs:
                    obj.name = name
                    with self.assertRaises(IOError):
                        cloud.load(path)
                    makedirs.assert_not_called()
                    obj.download.assert_not_called()

    def testInvalidProvider(self):
        """
        Test invalid provider identifier
        """

        # Test invalid external providers
        with self.assertRaises(ImportError):
            embeddings = Embeddings()
            embeddings.load(provider="ProviderNoExist", container="Invalid")

        with self.assertRaises(ImportError):
            embeddings = Embeddings()
            embeddings.load(provider="pprint.pprint", container="Invalid")

    def testLoadLink(self):
        """
        Test object destinations through a local directory link
        """

        with tempfile.TemporaryDirectory() as directory:
            cloud = ObjectStorage({"provider": "local", "container": "test", "key": directory})
            cloud.client = Mock()
            obj = Mock()
            obj.name = "nested/config.json"
            cloud.client.get_container.return_value.list_objects.return_value = [obj]
            path = os.path.join(directory, "output")
            os.makedirs(path)
            try:
                os.symlink(directory, os.path.join(path, "nested"), target_is_directory=True)
            except OSError as e:
                if getattr(e, "winerror", None) != 1314:
                    raise
                self.skipTest("Creating symbolic links requires permission")

            with self.assertRaises(IOError):
                cloud.load(path)
            obj.download.assert_not_called()

    def testLoadPaths(self):
        """
        Test nested object paths and prefix filtering
        """

        with tempfile.TemporaryDirectory() as directory:
            cloud = ObjectStorage({"provider": "local", "container": "test", "key": directory, "prefix": "index"})
            cloud.client = Mock()
            obj = Mock()
            obj.name = "index/nested/config.json"

            # Shares the "index" string prefix but is not inside the index folder
            other = Mock()
            other.name = "index-old/config.json"

            container = cloud.client.get_container.return_value
            container.list_objects.return_value = [obj, other]

            path = os.path.join(directory, "output")
            self.assertEqual(cloud.load(path), path)
            container.list_objects.assert_called_once_with(prefix="index")
            obj.download.assert_called_once_with(os.path.realpath(os.path.join(path, "nested", "config.json")), overwrite_existing=True)
            other.download.assert_not_called()
            self.assertTrue(os.path.isdir(os.path.join(path, "nested")))

    def testNotImplemented(self):
        """
        Test exceptions for non-implemented methods
        """

        cloud = Cloud({})

        self.assertRaises(NotImplementedError, cloud.exists, None)
        self.assertRaises(NotImplementedError, cloud.load, None)
        self.assertRaises(NotImplementedError, cloud.save, None)

    def testObjectStorage(self):
        """
        Test object storage integration
        """

        # Run tests with uncompressed and compressed index
        for path in ["cloud.object", "cloud.object.tar.gz"]:
            self.runTests(path, {"provider": "local", "container": f"cloud.{time.time()}", "key": tempfile.gettempdir()})

    def testObjectStorageExists(self):
        """
        Test object storage exists checks for objects under the configured prefix
        """

        with tempfile.TemporaryDirectory() as directory:
            # Existing empty container with no prefix
            os.makedirs(os.path.join(directory, "bucket"))
            cloud = {"provider": "local", "container": "bucket", "key": directory}
            remote = os.path.join(directory, "remote")
            self.assertFalse(Embeddings().exists(remote, cloud))

            # Save an index under prefix "first"
            first = {**cloud, "prefix": "first"}
            embeddings = Embeddings(keyword=True, content=True)
            embeddings.index(["first text", "second text"])
            embeddings.save(os.path.join(directory, "local"), first)
            embeddings.close()

            # Exists only for the saved prefix, not an unused or sibling prefix
            self.assertTrue(Embeddings().exists(remote, first))
            self.assertFalse(Embeddings().exists(remote, {**cloud, "prefix": "second"}))
            self.assertFalse(Embeddings().exists(remote, {**cloud, "prefix": "firs"}))

            # Ignore prefix folder marker objects and sibling prefixes
            storage = ObjectStorage({"provider": "local", "container": "test", "key": directory, "prefix": "index"})
            storage.client = Mock()
            folder = Mock()
            folder.name = "index/"
            sibling = Mock()
            sibling.name = "index-old/config.json"
            obj = Mock()
            obj.name = "index/config.json"

            container = storage.client.get_container.return_value
            container.list_objects.return_value = [folder, sibling]
            self.assertFalse(storage.exists())

            container.list_objects.return_value = [folder, sibling, obj]
            self.assertTrue(storage.exists())

    def testObjectStorageNested(self):
        """
        Test object storage save and load with files in subdirectories
        """

        with tempfile.TemporaryDirectory() as directory:
            cloud = {"provider": "local", "container": "nested", "key": directory}

            # Subindexes are stored in subdirectories of the index directory
            embeddings = Embeddings(keyword=True, content=True, indexes={"keyword": {"keyword": True}})
            embeddings.index(["first text", "second text"])
            embeddings.save(os.path.join(directory, "local"), cloud)

            # Load index from object storage into a new directory
            embeddings.load(os.path.join(directory, "remote"), cloud)
            result = embeddings.search("second", 1, index="keyword")
            embeddings.close()

            self.assertEqual([row["text"] for row in result], ["second text"])

    def testObjectStoragePrefix(self):
        """
        Test object storage save and load with a prefix
        """

        with tempfile.TemporaryDirectory() as directory:
            cloud = {"provider": "local", "container": "prefix", "key": directory, "prefix": os.sep.join(["base", "dir"])}

            embeddings = Embeddings(keyword=True, content=True)
            embeddings.index(["first text", "second text"])
            embeddings.save(os.path.join(directory, "local"), cloud)
            embeddings.close()

            # Index files must be at the root of the load path, not under the prefix
            embeddings = Embeddings()
            embeddings.load(os.path.join(directory, "remote"), cloud)
            result = embeddings.search("second", 1)
            embeddings.close()

            self.assertEqual([row["text"] for row in result], ["second text"])

    @patch("huggingface_hub.hf_hub_download")
    @patch("huggingface_hub.get_hf_file_metadata")
    @patch("huggingface_hub.upload_file")
    @patch("huggingface_hub.create_repo")
    def runHub(self, provider, create, upload, metadata, download):
        """
        Run huggingface-hub tests. This method mocks write operations since a token won't be available.
        """

        def filemeta(url, token):
            return (url, token) if "Invalid" not in url else None

        def filedownload(**kwargs):
            if "Invalid" in kwargs["repo_id"]:
                raise FileNotFoundError

            # Check for .gitattributes file
            if kwargs["filename"] == ".gitattributes":
                return attributes

            # Check for cloud index path
            if any(kwargs["filename"] == x for x in paths):
                return index

            # Use original method for all other requests
            return hf_hub_download(**kwargs)

        # Patch write methods since token will not be available
        create.return_value = None
        upload.return_value = None
        metadata.side_effect = filemeta
        download.side_effect = filedownload

        # Create dummy index
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Generate temp file path
        index = os.path.join(tempfile.gettempdir(), f"cloud.{provider}.tar.gz")
        self.embeddings.save(index)

        # Initialize attributes file
        # pylint: disable=R1732
        with tempfile.NamedTemporaryFile(mode="w", delete=False) as tmp:
            tmp.write("*.bin filter=lfs diff=lfs merge=lfs -text\n")
            attributes = tmp.name

        # Run tests with uncompressed and compressed index
        paths = [f"cloud.{provider}", f"cloud.{provider}.tar.gz"]
        for path in paths:
            self.runTests(path, {"provider": provider, "container": "neuml/txtai-intro"})

    def runTests(self, path, cloud):
        """
        Runs a series of cloud sync tests.
        """

        # Create an index for the list of text
        self.embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        # Generate temp file path
        index = os.path.join(tempfile.gettempdir(), path)

        # Test exists handles missing cloud storage object
        invalid = cloud.copy()
        invalid["container"] = "InvalidPathToTest"
        self.assertFalse(self.embeddings.exists(index, invalid))

        # Test exception raised when trying to load index and doesn't exist in cloud storage
        # pylint: disable=W0719
        with self.assertRaises(Exception):
            self.embeddings.load(index, invalid)

        # Save index
        self.embeddings.save(index, cloud)

        # Test object exists in cloud storage
        self.assertTrue(self.embeddings.exists(index, cloud))

        # Test object exists locally
        self.assertTrue(self.embeddings.exists(index))

        # Test index can be reloaded
        self.embeddings.load(index, cloud)

        # Search for best match
        result = self.embeddings.search("feel good story", 1)[0]
        self.assertEqual(result["text"], self.data[4])
