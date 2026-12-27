"""
Base API module tests
"""

import unittest

from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from txtai.api import API
from txtai.api.routers import embeddings


class TestBaseAPI(unittest.TestCase):
    """
    Tests for base API search query parameter parsing.
    """

    def setUp(self):
        """
        Create a minimal FastAPI client backed by an empty API instance.
        """

        self.api = API({})
        self.app = FastAPI()
        self.app.include_router(embeddings.router)
        self.client = TestClient(self.app, raise_server_exceptions=False)

    def testSearchInvalidLimit(self):
        """
        Test GET /search returns 422 when limit is not an integer
        """

        with patch("txtai.api.application.get", return_value=self.api):
            response = self.client.get("/search?query=test&limit=abc")

        self.assertEqual(response.status_code, 422)

    def testSearchInvalidParameters(self):
        """
        Test GET /search returns 422 when parameters is malformed or not a JSON object
        """

        with patch("txtai.api.application.get", return_value=self.api):
            self.assertEqual(self.client.get("/search?query=test&parameters={bad").status_code, 422)
            self.assertEqual(self.client.get("/search?query=test&parameters=[1,2]").status_code, 422)

    def testSearchInvalidWeights(self):
        """
        Test GET /search returns 422 when weights is not a float
        """

        with patch("txtai.api.application.get", return_value=self.api):
            response = self.client.get("/search?query=test&weights=abc")

        self.assertEqual(response.status_code, 422)

    def testSearchValidParams(self):
        """
        Test GET /search parses valid limit, weights, and JSON parameters
        """

        with patch("txtai.api.application.get", return_value=self.api), patch(
            "txtai.app.Application.search", return_value=[{"id": "1", "score": 0.9}]
        ) as mock_search:
            response = self.client.get('/search?query=test&limit=5&weights=0.5&parameters={"a":1}')

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [{"id": "1", "score": 0.9}])
        mock_search.assert_called_once_with("test", 5, 0.5, None, {"a": 1}, False)
