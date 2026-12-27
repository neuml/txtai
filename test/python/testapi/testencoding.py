"""
Encoding module tests
"""

import base64
import json
import os
import tempfile
import unittest
import urllib.parse

from io import BytesIO
from unittest.mock import patch

import msgpack
import numpy as np
import PIL

from fastapi import APIRouter, FastAPI, Response
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.testclient import TestClient

from txtai.api import application
from txtai.api.responses import JSONEncoder, JSONResponse, MessagePackResponse
from txtai.api.route import EncodingAPIRoute

# pylint: disable=C0411
from utils import Utils

# Configuration for image storage
INDEX = """
# Allow indexing of documents
writable: %s

embeddings:
    defaults: False
    content: True
    objects: %s
"""


class TestEncoding(unittest.TestCase):
    """
    API tests for response encoding
    """

    @staticmethod
    @patch.dict(os.environ, {"CONFIG": os.path.join(tempfile.gettempdir(), "testapi.yml"), "API_CLASS": "txtai.api.API"})
    def start(yaml):
        """
        Starts a mock FastAPI client.

        Args:
            yaml: input configuration
        """

        config = os.path.join(tempfile.gettempdir(), "testapi.yml")

        with open(config, "w", encoding="utf-8") as output:
            output.write(yaml)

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

        cls.client = TestEncoding.start(INDEX % ("True", "image"))

    def testImageFormats(self):
        """
        Test encoding WebP images and images without a format
        """

        # Convert image to WebP
        buffer = BytesIO()
        PIL.Image.new("RGB", (8, 8), (10, 20, 30)).save(buffer, format="WEBP")

        # Recreate model with image encoding and add image
        self.client = TestEncoding.start(INDEX % ("True", "image"))
        self.client.post("addimage", data={"uid": "webp"}, files={"data": buffer.getvalue()})
        self.client.get("index")

        query = urllib.parse.quote_plus("select id, object from txtai limit 1")
        results = self.client.get(f"search?query={query}").json()
        self.assertEqual(PIL.Image.open(BytesIO(base64.b64decode(results[0]["object"]))).format, "WEBP")

        # Test with messagepack encoding
        results = self.client.get(f"search?query={query}", headers={"Accept": "application/msgpack"}).content
        results = msgpack.unpackb(results)
        self.assertEqual(PIL.Image.open(BytesIO(results[0]["object"])).format, "WEBP")

        # Images created in memory don't have a format and are encoded as PNG
        image = PIL.Image.new("RGB", (8, 8), (10, 20, 30))
        for response in [JSONResponse, MessagePackResponse]:
            data = response([image]).body
            data = base64.b64decode(json.loads(data)[0]) if response == JSONResponse else msgpack.unpackb(data)[0]
            self.assertEqual(PIL.Image.open(BytesIO(data)).format, "PNG")

    def testImages(self):
        """
        Test image encoding
        """

        with open(Utils.PATH + "/books.jpg", "rb") as f:
            self.client.post("addimage", data={"uid": 0}, files={"data": f})
            self.client.get("index")

        query = urllib.parse.quote_plus("select id, object from txtai limit 1")
        results = self.client.get(f"search?query={query}").json()

        # Test reading image
        self.assertIsInstance(PIL.Image.open(BytesIO(base64.b64decode(results[0]["object"]))), PIL.Image.Image)

    def testInvalidInputs(self):
        """
        Test invalid parameter inputs
        """

        response = self.client.post("addimage", data={"uid": [0, 1]}, files={"data": b"123"})
        self.assertEqual(response.status_code, 422)

        response = self.client.post("addobject", data={"uid": [0, 1]}, files={"data": b"123"})
        self.assertEqual(response.status_code, 422)

    def testInvalidJSON(self):
        """
        Test that invalid JSON raises an exception
        """

        with self.assertRaises(TypeError):
            JSONEncoder().encode(np.random.rand(1, 1))

    def testMessagePack(self):
        """
        Test message pack encoding
        """

        # Validate binary encoding
        results = self.client.get("count", headers={"Accept": "application/msgpack"}).content
        self.assertEqual(results, b"\x01")

        # Validate query result
        query = urllib.parse.quote_plus("select id, object from txtai limit 1")
        results = self.client.get(f"search?query={query}", headers={"Accept": "application/msgpack"}).content
        results = msgpack.unpackb(results)

        # Test reading image
        self.assertIsInstance(PIL.Image.open(BytesIO(results[0]["object"])), PIL.Image.Image)

    def testMessagePackNonJSON(self):
        """
        Test non-JSON responses are returned unchanged when Accept is application/msgpack
        """

        router = APIRouter(route_class=EncodingAPIRoute)

        @router.get("/binary")
        def binary():
            return Response(b"\xff\xfb\x90\x00", headers={"Content-Disposition": "attachment;filename=speech.mp3"})

        @router.get("/json")
        def data():
            return {"ok": True}

        @router.get("/stream")
        def stream():
            return StreamingResponse(iter([b"chunk1", b"chunk2"]))

        @router.get("/text")
        def text():
            return PlainTextResponse("hello world")

        app = FastAPI()
        app.include_router(router)
        client = TestClient(app)

        headers = {"Accept": "application/msgpack"}

        response = client.get("/binary", headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"\xff\xfb\x90\x00")

        response = client.get("/json", headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/msgpack")
        self.assertEqual(msgpack.unpackb(response.content), {"ok": True})

        response = client.get("/stream", headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"chunk1chunk2")

        response = client.get("/text", headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, "hello world")

    def testObjects(self):
        """
        Test object encoding
        """

        # Recreate model with standard object encoding
        self.client = TestEncoding.start(INDEX % ("True", "True"))

        # Test various formats
        self.client.post("addobject", data={"uid": "id0"}, files={"data": b"1234"})
        self.client.post("addobject", files={"data": b"ABC"})
        self.client.post("addobject", data={"uid": "id1", "field": "object"}, files={"data": b"A1234"})
        self.client.get("index")

        query = urllib.parse.quote_plus("select id, object from txtai where id = 'id0' limit 1")
        results = self.client.get(f"search?query={query}").json()
        self.assertEqual(base64.b64decode(results[0]["object"]), b"1234")

        # Test with messagepack encoding
        results = self.client.get(f"search?query={query}", headers={"Accept": "application/msgpack"}).content
        results = msgpack.unpackb(results)
        self.assertEqual(results[0]["object"], b"1234")

        count = self.client.get("count").json()
        self.assertEqual(count, 3)

    def testReadOnly(self):
        """
        Test read only indexes
        """

        # Recreate model with standard object encoding
        self.client = TestEncoding.start(INDEX % ("False", "True"))

        # Test errors raised for write operations
        with open(Utils.PATH + "/books.jpg", "rb") as f:
            response = self.client.post("addimage", data={"uid": 0}, files={"data": f})
            self.assertEqual(response.status_code, 403)

        self.assertEqual(self.client.post("addobject", data={"uid": 0}, files={"data": b"1234"}).status_code, 403)
