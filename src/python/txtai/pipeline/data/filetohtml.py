"""
FileToHTML module
"""

import os
import re
import shutil

from html import escape

# Conditional import
try:
    from tika import detector, parser

    TIKA = True
except ImportError:
    TIKA = False

# Conditional import
try:
    from docling.document_converter import DocumentConverter

    DOCLING = True
except ImportError:
    DOCLING = False

# Conditional import
try:
    import liteparse

    LITEPARSE = True
except ImportError:
    LITEPARSE = False

# Conditional import
try:
    import opendockit

    OPENDOCKIT = True
except ImportError:
    OPENDOCKIT = False

from ..base import Pipeline


class FileToHTML(Pipeline):
    """
    File to HTML pipeline.
    """

    def __init__(self, backend="available"):
        """
        Creates a new File to HTML pipeline.

        Args:
            backend: backend to use to extract content, supports "tika", "docling", "liteparse", "opendockit" or
                     "available" (default) which finds the first available
        """

        # Lowercase backend parameter
        backend = backend.lower() if backend else None

        # Check for available backend
        if backend == "available":
            backend = (
                "tika"
                if Tika.available()
                else "docling" if Docling.available() else "liteparse" if LiteParse.available() else "opendockit" if OpenDocKit.available() else None
            )

        # Create backend instance
        self.backend = (
            Tika()
            if backend == "tika"
            else Docling() if backend == "docling" else LiteParse() if backend == "liteparse" else OpenDocKit() if backend == "opendockit" else None
        )

    def __call__(self, path):
        """
        Converts file at path to HTML. Returns None if no backend is available.

        Args:
            path: input file path|list

        Returns:
            html if a backend is available, otherwise returns None
        """

        # Convert each file when input is a list
        if isinstance(path, list):
            return [self(x) for x in path]

        return self.backend(path) if self.backend else None


class Backend:
    """
    Base File to HTML conversion backend.
    """

    def ishtml(self, path):
        """
        Detects if this file looks like HTML.

        Args:
            path: file path

        Returns:
            True if this is HTML
        """

        with open(path, "rb") as f:
            # Read first 1024 bytes, ignore encoding errors and strip leading/trailing whitespace
            content = f.read(1024)
            content = content.decode("ascii", errors="ignore").lower().strip()

            # Check for HTML
            return re.search(r"<!doctype\s+html|<html|<head|<body", content)


class Tika(Backend):
    """
    File to HTML conversion via Apache Tika.
    """

    @staticmethod
    def available():
        """
        Checks if a Java executable is available and Tika is installed.

        Returns:
            True if Java is available and Tika is installed, False otherwise
        """

        # Get path to Java executable
        java = os.environ.get("TIKA_JAVA", "java")

        # Return True if Java is available AND Tika is installed
        return shutil.which(java) is not None and TIKA

    def __init__(self):
        """
        Creates a new Tika instance.
        """

        if not Tika.available():
            raise ImportError('Tika engine is not available - install "pipeline" extra to enable. Also check that Java is available.')

    def __call__(self, path):
        """
        Parses content to HTML.

        Args:
            path: file path

        Returns:
            html
        """

        # Skip parsing if input is plain text or HTML
        mimetype = detector.from_file(path)
        if mimetype in ("text/plain", "text/html", "text/xhtml"):
            return None

        # Parse content to HTML
        parsed = parser.from_file(path, xmlContent=True)
        return parsed["content"]


class Docling(Backend):
    """
    File to HTML conversion via Docling.
    """

    @staticmethod
    def available():
        """
        Checks if Docling is available.

        Returns:
            True if Docling is available, False otherwise
        """

        return DOCLING

    def __init__(self):
        """
        Creates a new Docling instance.
        """

        if not Docling.available():
            raise ImportError('Docling engine is not available - install "pipeline" extra to enable')

        self.converter = DocumentConverter()

    def __call__(self, path):
        """
        Parses content to HTML.

        Args:
            path: file path

        Returns:
            html
        """

        # Skip parsing if input is HTML
        if self.ishtml(path):
            return None

        # Parse content to HTML
        html = self.converter.convert(path).document.export_to_html(html_head="<head/>")

        # Normalize HTML and return
        return self.normalize(html)

    def normalize(self, html):
        """
        Applies normalization rules to make HTML consistent with other text extraction backends.

        Args:
            html: input html

        Returns:
            normalized html
        """

        # Wrap content with a body tag, if necessary
        html = html.replace("<head/>", "<head/><body>").replace("</html>", "</body></html>") if "<body>" not in html else html

        # Remove bullets from list items
        html = re.sub(r"<li>\xb7 ", r"<li>", html)

        # Add spacing between paragraphs
        return html.replace("</p>", "</p><p/>")


class LiteParse(Backend):
    """
    File to HTML conversion via LiteParse.
    """

    @staticmethod
    def available():
        """
        Checks if LiteParse is available.

        Returns:
            True if LiteParse is available, False otherwise
        """

        return LITEPARSE

    def __init__(self):
        """
        Creates a new LiteParse instance.
        """

        if not LiteParse.available():
            raise ImportError('LiteParse is not available - install "pipeline" extra to enable')

        self.liteparse = liteparse.LiteParse(output_format="markdown")

    def __call__(self, path):
        """
        Parses content to HTML.

        Args:
            path: file path

        Returns:
            html
        """

        # Skip parsing if input is HTML
        if self.ishtml(path):
            return None

        # Output text
        output = ["<html><body>"]

        # Iterate over each parsed page
        for page in self.liteparse.parse(path).text.split("\n\n-----\n\n"):
            # Escape Markdown text so that text such as "<tag>" stays text
            output.append(f"<div class='page'>{escape(page, quote=False)}</div>")

        output.append("</body></html>")

        return "\n".join(output)


class OpenDocKit(Backend):
    """
    File to HTML conversion via OpenDocKit.
    """

    @staticmethod
    def available():
        """
        Checks if OpenDocKit is available.

        Returns:
            True if OpenDocKit is available, False otherwise
        """

        return OPENDOCKIT

    def __init__(self):
        """
        Creates a new OpenDocKit instance.
        """

        if not OpenDocKit.available():
            raise ImportError('OpenDocKit is not available - install "pipeline" extra to enable')

        # Read documents to the end, without page markers and without decoding images
        self.options = opendockit.ConvertOptions(max_chars=None, page_markers=False, decode_images=False)

    def __call__(self, path):
        """
        Parses content to HTML.

        Args:
            path: file path

        Returns:
            html
        """

        # Skip parsing if input is HTML
        if self.ishtml(path):
            return None

        # Parse content to Markdown
        result = opendockit.convert_file(path, self.options)
        pages = [section.text for section in result.sections if section.kind == opendockit.SectionKind.PAGE]

        # Return documents without pages as text, which splits sections on Markdown headings
        if not pages:
            return self.escape(result.text) if result.text.strip() else "<html><body></body></html>"

        # Output text
        output = ["<html><body>"]

        # Add each page followed by a paragraph break
        for page in pages:
            output.append(f"<div class='page'>{self.escape(page)}</div><p/>")

        output.append("</body></html>")

        return "\n".join(output)

    def escape(self, text):
        """
        Escapes Markdown text so that text such as "<tag>" stays text. Line breaks in table cells are replaced with spaces.

        Args:
            text: markdown text

        Returns:
            escaped text
        """

        lines = [line.replace("<br>", " ") if line.startswith("|") else line for line in text.split("\n")]
        return escape("\n".join(lines), quote=False)
