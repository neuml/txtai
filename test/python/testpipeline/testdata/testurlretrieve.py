"""
URLRetrieve module tests
"""

import contextlib
import gzip
import unittest

from http.client import IncompleteRead
from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Thread
from urllib.request import build_opener

from txtai.pipeline import URLRetrieve
from txtai.pipeline.data.urlretrieve import SafeRedirectHandler


class RequestHandler(BaseHTTPRequestHandler):
    """
    Test HTTP handler.
    """

    def do_GET(self):
        """
        GET request handler.
        """

        if self.path == "/valid":
            redirect = "https://github.com/neuml/txtai"
        elif self.path == "/invalid":
            redirect = "http://127.0.0.1"
        elif self.path == "/same":
            redirect = "http://127.0.0.1:8006/headers"
        elif self.path == "/cross":
            redirect = "http://localhost:8006/headers"
        else:
            redirect = None

        if redirect:
            self.send_response(301)
            self.send_header("Location", redirect)
            self.end_headers()
        else:
            # Echo back credential headers, request path or return test data
            if self.path == "/headers":
                response = f"{self.headers.get('Authorization')}|{self.headers.get('Cookie')}".encode("utf-8")
            elif self.path.startswith("/echo"):
                response = self.path.encode("utf-8")
            else:
                response = "test".encode("utf-8")

            self.send_response(200)
            self.send_header("content-type", "text/plain")
            if self.path == "/gzip":
                response = gzip.compress(response)
                self.send_header("Content-Encoding", "gzip")
            if self.path != "/unknown":
                self.send_header("content-length", 10 if self.path == "/short" else len(response))
            self.end_headers()

            self.wfile.write(response)
            self.wfile.flush()


class TestURLRetrieve(unittest.TestCase):
    """
    URLRetrieve tests.
    """

    @classmethod
    def setUpClass(cls):
        """
        Create mock http server
        """

        cls.httpd = HTTPServer(("127.0.0.1", 8006), RequestHandler)

        server = Thread(target=cls.httpd.serve_forever, daemon=True)
        server.start()

    @classmethod
    def tearDownClass(cls):
        """
        Shutdown mock http server.
        """

        cls.httpd.shutdown()

    def testEncode(self):
        """
        Test urls with spaces and non-ASCII characters are percent-encoded
        """

        urlretrieve = URLRetrieve()

        for path, expected in [
            ("/echo/München", b"/echo/M%C3%BCnchen"),
            ("/echo/東京?q=größe", b"/echo/%E6%9D%B1%E4%BA%AC?q=gr%C3%B6%C3%9Fe"),
            ("/echo/annual report.pdf", b"/echo/annual%20report.pdf"),
            # Already encoded sequences and reserved characters are not changed
            ("/echo/M%C3%BCnchen%2Fa;b=1/@c+d?x=1&y=a%20b,c+d&z=/?:", b"/echo/M%C3%BCnchen%2Fa;b=1/@c+d?x=1&y=a%20b,c+d&z=/?:"),
        ]:
            with self.subTest(path=path):
                self.assertEqual(urlretrieve(f"http://127.0.0.1:8006{path}"), expected)

        # Host names are not percent-encoded
        self.assertEqual(urlretrieve.encode("https://user@bücher.example:8443/ä#ö"), "https://user@bücher.example:8443/%C3%A4#ö")

    def testReadLimit(self):
        """
        Test complete, oversized and incomplete responses
        """

        url = "http://127.0.0.1:8006"
        retrieve = URLRetrieve(readlimit=4)
        for path in ["/data", "/unknown"]:
            with self.subTest(path=path):
                self.assertEqual(retrieve(url + path), b"test")
                with self.assertRaisesRegex(IOError, "read limit"):
                    URLRetrieve(readlimit=3)(url + path)

        # Read limit is disabled
        for limit in [None, -1]:
            with self.subTest(limit=limit):
                self.assertEqual(URLRetrieve(readlimit=limit)(url + "/data"), b"test")

        with self.assertRaises(IncompleteRead):
            URLRetrieve()(url + "/short")

        self.assertEqual(gzip.decompress(URLRetrieve()(url + "/gzip")), b"test")

    def testRedirect(self):
        """
        Test redirects
        """

        urlretrieve = URLRetrieve(safeopen=True)

        # Test redirect handler
        opener = build_opener(SafeRedirectHandler(urlretrieve))

        # Test valid direct
        with contextlib.closing(opener.open("http://127.0.0.1:8006/valid")) as connection:
            self.assertTrue("txtai is an all-in-one AI framework" in str(connection.read()))

        # Test invalid redirect
        with self.assertRaises(IOError):
            contextlib.closing(opener.open("http://127.0.0.1:8006/invalid"))

    def testRedirectHeaders(self):
        """
        Test credential headers are only sent to the same origin on redirects
        """

        urlretrieve = URLRetrieve(headers={"Authorization": "Bearer token", "Cookie": "session=value"})

        # Same origin redirect keeps credential headers
        self.assertEqual(urlretrieve("http://127.0.0.1:8006/same"), b"Bearer token|session=value")

        # Cross origin redirect drops credential headers
        self.assertEqual(urlretrieve("http://127.0.0.1:8006/cross"), b"None|None")

        # Validate origin checks
        handler = SafeRedirectHandler(urlretrieve)
        self.assertTrue(handler.sameorigin("http://example.com/a", "https://example.com/b"))
        self.assertTrue(handler.sameorigin("https://example.com/a", "https://EXAMPLE.com:443/b"))
        self.assertFalse(handler.sameorigin("https://example.com/a", "http://example.com/b"))
        self.assertFalse(handler.sameorigin("https://example.com/a", "https://example.com:8443/b"))
        self.assertFalse(handler.sameorigin("https://example.com/a", "https://other.com/b"))

    def testRetrieve(self):
        """
        Test retrieval
        """

        urlretrieve = URLRetrieve()
        data = urlretrieve("http://127.0.0.1:8006/data")
        self.assertEqual(data, b"test")

        # List input
        self.assertEqual(urlretrieve(["http://127.0.0.1:8006/data"]), [b"test"])

    def testSafeopen(self):
        """
        Test safeopen checks
        """

        urlretrieve = URLRetrieve(safeopen=True)

        # Verify that local ip addresses fail
        with self.assertRaises(IOError):
            urlretrieve("http://127.0.0.1")

        with self.assertRaises(IOError):
            urlretrieve("https://127.0.0.1")

        with self.assertRaises(IOError):
            urlretrieve("https://[::1]")

        # Verify that validation also runs for urls that are percent-encoded
        for url in ("http://127.0.0.1:8006/echo/München", "https://user@[::1]/annual report.pdf?q=größe"):
            with self.assertRaisesRegex(IOError, "Safeopen URL validation failed"):
                urlretrieve(url)

        # Verify that NAT64 addresses with private IPv4 fail
        for ip in ("192.168.1.1", "169.254.169.254"):
            with self.assertRaises(IOError):
                urlretrieve(f"http://[64:ff9b::{ip}]")

        # Verify that NAT64 addresses with public IPv4 pass validation
        self.assertFalse(urlretrieve.isprivateip("64:ff9b::8.8.8.8"))
