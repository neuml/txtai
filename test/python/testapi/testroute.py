"""
Route module tests
"""

import unittest

import msgpack

from fastapi import APIRouter, FastAPI, Response
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.testclient import TestClient

from txtai.api.route import EncodingAPIRoute


class TestRoute(unittest.TestCase):
    """
    EncodingAPIRoute tests
    """

    @classmethod
    def setUpClass(cls):
        """
        Create FastAPI test client with EncodingAPIRoute endpoints.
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
        cls.client = TestClient(app)

    def testBinaryMessagePackAccept(self):
        """
        Test binary response is returned unchanged when Accept is application/msgpack
        """

        response = self.client.get("/binary", headers={"Accept": "application/msgpack"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"\xff\xfb\x90\x00")

    def testJsonMessagePackAccept(self):
        """
        Test JSON response is encoded as MessagePack when Accept is application/msgpack
        """

        response = self.client.get("/json", headers={"Accept": "application/msgpack"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/msgpack")
        self.assertEqual(msgpack.unpackb(response.content), {"ok": True})

    def testStreamMessagePackAccept(self):
        """
        Test streaming response is returned unchanged when Accept is application/msgpack
        """

        response = self.client.get("/stream", headers={"Accept": "application/msgpack"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"chunk1chunk2")

    def testTextMessagePackAccept(self):
        """
        Test plain text response is returned unchanged when Accept is application/msgpack
        """

        response = self.client.get("/text", headers={"Accept": "application/msgpack"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, "hello world")
