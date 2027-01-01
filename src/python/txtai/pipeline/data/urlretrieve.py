"""
URLRetrieve module
"""

import contextlib
import ipaddress
import socket
import string

from http.client import HTTPConnection, HTTPSConnection, IncompleteRead
from urllib.parse import quote, urlparse, urlsplit, urlunsplit
from urllib.request import (
    HTTPDefaultErrorHandler,
    HTTPErrorProcessor,
    HTTPHandler,
    HTTPSHandler,
    HTTPRedirectHandler,
    OpenerDirector,
    Request,
    UnknownHandler,
)

from ..base import Pipeline


class URLRetrieve(Pipeline):
    """
    Retrieves content from HTTP(s) URLs.
    """

    def __init__(self, headers=None, safeopen=False, timeout=30, readlimit=100 * 1024 * 1024):
        """
        Creates a new URLRetrieve pipeline.

        Args:
            headers: http headers
            safeopen: if safe validation checks should be enabled
            timeout: default socket timeout
            readlimit: maximum response size in bytes, larger responses raise IOError
        """

        # HTTP headers
        self.headers = headers if headers else {}

        # Safeopen mode
        self.safeopen = safeopen

        # Socket timeout
        self.timeout = timeout

        # Read limit
        self.readlimit = readlimit

        # Create a blank opener
        self.opener = OpenerDirector()

        # Register handlers
        for handler in [
            UnknownHandler(),
            HTTPDefaultErrorHandler(),
            HTTPErrorProcessor(),
            SafeHTTPHandler(self),
            SafeHTTPSHandler(self),
            SafeRedirectHandler(self),
        ]:
            self.opener.add_handler(handler)

    def __call__(self, url):
        """
        Retrieves content from url.

        Args:
            url: input url|list

        Returns:
            data
        """

        # Retrieve each url when input is a list
        if isinstance(url, list):
            return [self(x) for x in url]

        with contextlib.closing(self.opener.open(Request(self.encode(url), headers=self.headers), timeout=self.timeout)) as connection:
            if self.readlimit is None or self.readlimit < 0:
                return connection.read()

            # Probe one extra byte even when the response has no Content-Length.
            data = connection.read(self.readlimit + 1)
            if len(data) > self.readlimit:
                raise IOError(f"Response exceeds read limit of {self.readlimit} bytes")

            # A bounded HTTPResponse.read can return early with bytes still outstanding.
            if connection.length:
                raise IncompleteRead(data, connection.length)

            return data

    def encode(self, url):
        """
        Percent-encodes spaces and non-ASCII characters in the path and query of a URL, same as a web browser. These characters
        can't be sent in a HTTP request. Existing percent-encoded sequences are not changed.

        Args:
            url: input url

        Returns:
            encoded url
        """

        parts = urlsplit(url)
        path, query = (quote(x, safe=string.punctuation) for x in (parts.path, parts.query))

        return urlunsplit((parts.scheme, parts.netloc, path, query, parts.fragment))

    def isprivateurl(self, url):
        """
        Checks if URL refers to a private/internal IP address.

        Args:
            url: input url

        Returns:
            True if this is a private url, false otherwise
        """

        # Assume the url is private until proven otherwise
        private = True

        try:
            host = urlparse(url).hostname
            if host:
                _, private = self.resolveip(host)

        # pylint: disable=W0718
        except Exception:
            pass

        return private

    def resolveip(self, host):
        """
        Resolves the IP Address for host.

        Args:
            host: host name

        Returns:
            (ip address, True if this is a private ip)
        """

        # Resolve IP Address
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)

        # Collect all IP Addresses
        addresses = []
        for family, _, _, _, sockaddr in infos:
            ip = sockaddr[0]
            addresses.append((family, ip, self.isprivateip(ip)))

        # Prefer IPv4 + private=False
        _, ip, private = sorted(addresses, key=lambda x: (x[2], x[0]))[0]

        return (ip, private)

    def isprivateip(self, ip):
        """
        Checks if IP address or embedded IPv4 address is private/internal.

        Args:
            ip: IP address

        Returns:
            True if address is private, False otherwise
        """

        address = ipaddress.ip_address(ip)

        # Validate outer address
        if not address.is_global:
            return True

        # Check IPv4 embedded in IPv6
        if isinstance(address, ipaddress.IPv6Address):
            embedded = address.ipv4_mapped or address.sixtofour

            if embedded is None and (address in ipaddress.ip_network("64:ff9b::/96") or address in ipaddress.ip_network("::/96")):
                embedded = ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)

            if embedded and not embedded.is_global:
                return True

        return False


class SafeHTTPConnection(HTTPConnection):
    """
    HTTPConnection that pins to a supplied IP.
    """

    def __init__(self, host, ip, **kwargs):
        super().__init__(host, **kwargs)
        self.ip = ip

    def connect(self):
        self.sock = socket.create_connection(
            (self.ip, self.port),
            self.timeout,
            self.source_address,
        )


class SafeHTTPSConnection(HTTPSConnection):
    """
    HTTPSConnection that pins to a supplied IP.
    """

    def __init__(self, host, ip, **kwargs):
        super().__init__(host, **kwargs)
        self.ip = ip

    def connect(self):
        raw = socket.create_connection(
            (self.ip, self.port),
            self.timeout,
            self.source_address,
        )

        self.sock = self._context.wrap_socket(raw, server_hostname=self.host)


class SafeHTTPHandler(HTTPHandler):
    """
    SafeHTTPHandler that validates and pins a connection to an IP.
    """

    def __init__(self, instance):
        """
        Stores the current instance.

        Args:
            instance: validation instance
        """

        # Call parent constructor
        super().__init__()

        self.instance = instance

    def http_open(self, req):
        host = urlparse(req.full_url).hostname

        # Validate and pin the IP Address
        ip, private = self.instance.resolveip(host)
        if self.instance.safeopen and private:
            raise IOError(f"Safeopen URL validation failed: host={host}")

        return self.do_open(
            lambda host, **kwargs: SafeHTTPConnection(host, ip, **kwargs),
            req,
        )


class SafeHTTPSHandler(HTTPSHandler):
    """
    SafeHTTPSHandler that validates and pins a connection to an IP.
    """

    def __init__(self, instance):
        """
        Stores the current instance.

        Args:
            instance: validation instance
        """

        # Call parent constructor
        super().__init__()

        self.instance = instance

    def https_open(self, req):
        host = urlparse(req.full_url).hostname

        # Validate and pin the IP Address
        ip, private = self.instance.resolveip(host)
        if self.instance.safeopen and private:
            raise IOError(f"Safeopen URL validation failed: host={host}")

        return self.do_open(
            lambda host, **kwargs: SafeHTTPSConnection(host, ip, **kwargs),
            req,
        )


class SafeRedirectHandler(HTTPRedirectHandler):
    """
    Custom HTTPRedirectHandler that runs safe open url validation for each redirect hop. Credential headers are
    removed when a redirect goes to a different origin.
    """

    def __init__(self, instance):
        """
        Stores the current instance.

        Args:
            instance: validation instance
        """

        self.instance = instance

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Validate redirects are safe
        if self.instance.safeopen and self.instance.isprivateurl(newurl):
            raise IOError(f"Safeopen URL validation failed: url={newurl}")

        # Pass through when URL is safe
        request = super().redirect_request(req, fp, code, msg, headers, newurl)

        # Don't forward credentials to a different origin
        if request and not self.sameorigin(req.full_url, request.full_url):
            for name in list(request.headers):
                if name.lower() in ("authorization", "cookie", "proxy-authorization"):
                    del request.headers[name]

        return request

    def sameorigin(self, url, newurl):
        """
        Checks if a redirect url has the same origin as the original url. An upgrade from http to https on the
        same host and default ports is also considered the same origin.

        Args:
            url: original url
            newurl: redirect url

        Returns:
            True if the origin is the same, False otherwise
        """

        url, newurl = urlparse(url), urlparse(newurl)
        ports = {"http": 80, "https": 443}

        # Origin with default ports resolved
        scheme, host, port = (
            url.scheme.lower(),
            url.hostname,
            url.port if url.port is not None else ports.get(url.scheme.lower()),
        )
        newscheme, newhost, newport = (
            newurl.scheme.lower(),
            newurl.hostname,
            newurl.port if newurl.port is not None else ports.get(newurl.scheme.lower()),
        )

        # Same origin or http to https upgrade on default ports
        upgrade = (scheme, port, newscheme, newport) == ("http", 80, "https", 443)
        return host == newhost and ((scheme, port) == (newscheme, newport) or upgrade)
