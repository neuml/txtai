"""
Optional module tests
"""

import importlib
import sys
import unittest

from unittest.mock import patch

# pylint: disable=C0415,W0611,W0621
import timm
import txtai
from txtai import api


class TestOptional(unittest.TestCase):
    """
    Optional tests. Simulates optional dependencies not being installed.
    """

    @classmethod
    def setUpClass(cls):
        """
        Simulate optional packages not being installed
        """

        modules = [
            "aiohttp",
            "ai_edge_litert.compiled_model",
            "annoy",
            "bitsandbytes",
            "bs4",
            "chonkie",
            "croniter",
            "docling.document_converter",
            "duckdb",
            "faiss",
            "fastapi",
            "fastmcp",
            "ggml",
            "gliner",
            "grandcypher",
            "grand",
            "hnswlib",
            "httpx",
            "imagehash",
            "libcloud.storage.providers",
            "litellm",
            "liteparse",
            "litert_lm",
            "llama_cpp",
            "mcp",
            "milvus_lite",
            "model2vec",
            "model2vec.sparse",
            "msgpack",
            "networkx",
            "nltk",
            "onnxmltools",
            "onnxruntime",
            "onnxruntime.quantization",
            "openai",
            "opendockit",
            "pandas",
            "peft",
            "pgvector",
            "PIL",
            "rabitqlib",
            "rich",
            "scipy",
            "scipy.sparse",
            "sentence_transformers",
            "sklearn.decomposition",
            "smolagents",
            "sounddevice",
            "soundfile",
            "sqlalchemy",
            "sqlite_vec",
            "staticvectors",
            "tika",
            "ttstokenizer",
            "turbovec",
            "xmltodict",
            "zvec",
        ]

        # Get handle to all currently loaded txtai modules
        modules = modules + [key for key in sys.modules if key.startswith("txtai")]
        cls.modules = {module: None for module in modules}

        # Replace loaded modules with stubs. Save modules for later reloading
        for module in cls.modules:
            if module in sys.modules:
                cls.modules[module] = sys.modules[module]

            # Remove txtai modules. Set optional dependencies to None to prevent reloading.
            if "txtai" in module:
                if module in sys.modules:
                    del sys.modules[module]
            else:
                sys.modules[module] = None

    @classmethod
    def tearDownClass(cls):
        """
        Resets modules environment back to initial state.
        """

        # Reset replaced modules in setup
        for key, value in cls.modules.items():
            if value:
                sys.modules[key] = value
            else:
                del sys.modules[key]

    def testAgent(self):
        """
        Test missing agent dependencies
        """

        from txtai.agent import Agent
        from txtai.agent.tool import MCPTool, WebSearchTool

        with self.assertRaises(ImportError):
            Agent(llm="hf-internal-testing/tiny-random-LlamaForCausalLM", max_steps=1)

        with self.assertRaises(ImportError):
            MCPTool.load("http://localhost:8000/mcp")

        with self.assertRaises(ImportError):
            WebSearchTool()

    def testANN(self):
        """
        Test missing ANN dependencies
        """

        from txtai.ann import ANNFactory, SparseANNFactory

        # Test dense methods
        with self.assertRaises(ImportError):
            ANNFactory.create({"backend": "annoy"})

        with self.assertRaises(ImportError):
            ANNFactory.create({"backend": "faiss"})

        with self.assertRaises(ImportError):
            ANNFactory.create({"backend": "ggml"})

        with self.assertRaises(ImportError):
            ANNFactory.create({"backend": "hnsw"})

        with self.assertRaises(ImportError):
            ANNFactory.create({"backend": "milvus"})

        with self.assertRaises(ImportError):
            ANNFactory.create({"backend": "pgvector"})

        with self.assertRaises(ImportError):
            ANNFactory.create({"backend": "rabitq"})

        with self.assertRaises(ImportError):
            ANNFactory.create({"backend": "sqlite"})

        with self.assertRaises(ImportError):
            ANNFactory.create({"backend": "torch", "torch": {"quantize": True}})

        with self.assertRaises(ImportError):
            ANNFactory.create({"backend": "turbovec"})

        with self.assertRaises(ImportError):
            ANNFactory.create({"backend": "zvec"})

        # Test sparse methods
        with self.assertRaises(ImportError):
            SparseANNFactory.create({"backend": "ivfsparse"})

        with self.assertRaises(ImportError):
            SparseANNFactory.create({"backend": "milvussparse"})

        with self.assertRaises(ImportError):
            SparseANNFactory.create({"backend": "pgsparse"})

        with self.assertRaises(ImportError):
            SparseANNFactory.create({"backend": "zvecsparse"})

    def testApi(self):
        """
        Test missing api dependencies
        """

        from txtai.api import API, Cluster

        self.assertIsNone(API({}).cluster)
        with self.assertRaisesRegex(ImportError, "api-cluster"):
            Cluster({"shards": []})

        with self.assertRaisesRegex(ImportError, "api-cluster"):
            API({"cluster": {"shards": []}})

        with self.assertRaises(ImportError):
            from txtai.api import app

    def testApiCluster(self):
        """
        Test clustering without server or MCP dependencies
        """

        from txtai.api import cluster

        try:
            with patch.dict(sys.modules, {"aiohttp": self.modules["aiohttp"]}):
                importlib.reload(cluster)
                self.assertEqual(cluster.Cluster({"shards": []}).count(), 0)
        finally:
            importlib.reload(cluster)

    def testApiServer(self):
        """
        Test the server without clustering or MCP dependencies
        """

        with patch.dict(sys.modules, {name: self.modules[name] for name in ("fastapi", "httpx", "msgpack", "PIL")}):
            from txtai.api import application

            with patch.object(application.Application, "read", return_value={"mcp": False}):
                self.assertIsNone(application.initialize(application.create()))
                self.assertIsNone(application.get().cluster)

            with self.assertRaisesRegex(ImportError, "api-mcp"):
                application.mcpserver(application.create(), True)

    def testCloud(self):
        """
        Test missing cloud dependencies
        """

        from txtai.cloud import ObjectStorage

        with self.assertRaises(ImportError):
            ObjectStorage(None)

    def testConsole(self):
        """
        Test missing console dependencies
        """

        from txtai.console import Console

        with self.assertRaises(ImportError):
            Console()

    def testDatabase(self):
        """
        Test missing database dependencies
        """

        from txtai.database import Client, DuckDB, ImageEncoder

        with self.assertRaises(ImportError):
            Client({})

        with self.assertRaises(ImportError):
            DuckDB({})

        with self.assertRaises(ImportError):
            ImageEncoder()

    def testGraph(self):
        """
        Test missing graph dependencies
        """

        from txtai.graph import GraphFactory, Query

        with self.assertRaises(ImportError):
            GraphFactory.create({"backend": "networkx"})

        with self.assertRaises(ImportError):
            GraphFactory.create({"backend": "rdbms"})

        with self.assertRaises(ImportError):
            Query()

    def testModel(self):
        """
        Test missing model dependencies
        """

        from txtai.embeddings import Reducer
        from txtai.models import OnnxModel

        with self.assertRaises(ImportError):
            Reducer()

        with self.assertRaises(ImportError):
            OnnxModel(None)

    # pylint: disable=R0915
    def testPipeline(self):
        """
        Test missing pipeline dependencies
        """

        from txtai.pipeline import (
            AudioMixer,
            AudioStream,
            Caption,
            Entity,
            FileToHTML,
            HFOnnx,
            HFTrainer,
            HTMLToMarkdown,
            ImageHash,
            LiteLLM,
            LiteRT,
            LlamaCpp,
            Microphone,
            MLOnnx,
            Objects,
            OpenAI,
            OpenCode,
            Segmentation,
            Tabular,
            TextToAudio,
            TextToSpeech,
            Transcription,
            Translation,
        )

        with self.assertRaises(ImportError):
            AudioMixer()

        with self.assertRaises(ImportError):
            AudioStream()

        with self.assertRaises(ImportError):
            Caption()

        with self.assertRaises(ImportError):
            Entity("neuml/gliner-bert-tiny")

        with self.assertRaises(ImportError):
            FileToHTML(backend="docling")

        with self.assertRaises(ImportError):
            FileToHTML(backend="liteparse")

        with self.assertRaises(ImportError):
            FileToHTML(backend="opendockit")

        with self.assertRaises(ImportError):
            FileToHTML(backend="tika")

        with self.assertRaises(ImportError):
            HFOnnx()("google/bert_uncased_L-2_H-128_A-2", quantize=True)

        with self.assertRaises(ImportError):
            HFTrainer()(None, None, lora=True)

        with self.assertRaises(ImportError):
            HTMLToMarkdown()

        with self.assertRaises(ImportError):
            ImageHash()

        with self.assertRaises(ImportError):
            LiteLLM("huggingface/t5-small")

        with self.assertRaises(ImportError):
            LiteRT("litert-community/SmolLM2-360M-Instruct/SmolLM2_360M_instruct.litertlm")

        with self.assertRaises(ImportError):
            LlamaCpp("TheBloke/TinyLlama-1.1B-Chat-v0.3-GGUF/tinyllama-1.1b-chat-v0.3.Q2_K.gguf")

        with self.assertRaises(ImportError):
            Microphone()

        with self.assertRaises(ImportError):
            MLOnnx()

        with self.assertRaises(ImportError):
            Objects()

        with self.assertRaises(ImportError):
            OpenAI("openai/gpt-4o")

        with self.assertRaises(ImportError):
            OpenCode("opencode")

        with self.assertRaises(ImportError):
            Segmentation(sentences=True)

        with self.assertRaises(ImportError):
            Segmentation(chunker="token")

        with self.assertRaises(ImportError):
            Tabular()

        with self.assertRaises(ImportError):
            TextToAudio()

        with self.assertRaises(ImportError):
            TextToSpeech()

        with self.assertRaises(ImportError):
            Transcription()

        with self.assertRaises(ImportError):
            Translation().detect(["test"])

    def testScoring(self):
        """
        Test missing scoring dependencies
        """

        from txtai.scoring import ScoringFactory

        with self.assertRaises(ImportError):
            ScoringFactory.create({"method": "pgtext"})

    def testSerialize(self):
        """
        Test missing serialization dependencies
        """

        from txtai.serialize import ImageSerializer, MessagePack

        with self.assertRaises(ImportError):
            ImageSerializer()

        with self.assertRaises(ImportError):
            MessagePack()

    def testVectors(self):
        """
        Test missing vector dependencies
        """

        from txtai.vectors import SparseVectors, VectorsFactory, SparseVectorsFactory
        from txtai.util import SparseArray

        # Test dense vectors
        with self.assertRaises(ImportError):
            VectorsFactory.create({"method": "litellm", "path": "huggingface/sentence-transformers/all-MiniLM-L6-v2"}, None)

        with self.assertRaises(ImportError):
            VectorsFactory.create({"method": "litert", "path": "neuml/bert-hash-nano-embeddings-litert/bert-hash-nano-embeddings-int4.tflite"}, None)

        with self.assertRaises(ImportError):
            VectorsFactory.create({"method": "llama.cpp", "path": "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q2_K.gguf"}, None)

        with self.assertRaises(ImportError):
            VectorsFactory.create({"method": "model2vec", "path": "minishlab/M2V_base_output"}, None)

        with self.assertRaises(ImportError):
            VectorsFactory.create({"method": "onnx", "path": "sentence-transformers/all-MiniLM-L6-v2/onnx/model.onnx"}, None)

        with self.assertRaises(ImportError):
            VectorsFactory.create({"method": "openai", "path": "openai/text-embedding-3-small"}, None)

        with self.assertRaises(ImportError):
            VectorsFactory.create({"method": "sentence-transformers", "path": "sentence-transformers/nli-mpnet-base-v2"}, None)

        with self.assertRaises(ImportError):
            VectorsFactory.create({"method": "words"}, None)

        # Test default model
        model = VectorsFactory.create({"path": "sentence-transformers/all-MiniLM-L6-v2"}, None)
        self.assertIsNotNone(model)

        # Test sparse vectors
        with self.assertRaises(ImportError):
            SparseVectors(None, None, None)

        with self.assertRaises(ImportError):
            SparseVectorsFactory.create({"method": "model2vec", "path": "minishlab/shimmer"}, None)

        with self.assertRaises(ImportError):
            SparseVectorsFactory.create({"method": "sentence-transformers", "path": "sparse-encoder-testing/splade-bert-tiny-nq"}, None)

        with self.assertRaises(ImportError):
            SparseArray()

    def testWorkflow(self):
        """
        Test missing workflow dependencies
        """

        from txtai.workflow import ExportTask, ImageTask, ServiceTask, StorageTask, Workflow

        with self.assertRaises(ImportError):
            ExportTask()

        with self.assertRaises(ImportError):
            ImageTask()

        with self.assertRaises(ImportError):
            ServiceTask()

        with self.assertRaises(ImportError):
            StorageTask()

        with self.assertRaises(ImportError):
            Workflow([], workers=1).schedule(None, [])
