"""
Read imports
"""

import os
import re

from .base import Tool

from ...pipeline import Textractor


class ReadTool(Tool):
    """
    The ReadTool retrieves file or url content. This tool automatically extracts text content from
    binary files using the Textractor pipeline.
    """

    # pylint: disable=W0231
    def __init__(self, maxlength=40000):
        """
        Creates a ReadTool.

        Args:
            maxlength: Truncate content above this maxlength
        """

        # Tool parameters
        self.name = "read"
        self.description = (
            "Implementation of a file read tool. Returns file content. Also supports reading web content. "
            "Use this tool to browse webpages in addition to reading files."
        )
        self.inputs = {"path": {"type": "string", "description": "File path or url"}}
        self.output = "any"

        # Create textractor instance
        self.textractor = Textractor()
        self.maxlength = maxlength

        # Validate parameters and initialize tool
        super().__init__()

    # pylint: disable=W0221
    def forward(self, path):
        """
        Reads content from path.

        Args:
            path: file path or url

        Returns:
            content
        """

        # Validate file path exists or is a valid URL
        valid, _ = self.textractor.safeopen.valid(path)
        if not valid:
            raise FileNotFoundError(f"File not found: {path}")

        # Return local text files as is. Text extraction parses content as HTML and collapses whitespace.
        content = self.text(valid) if os.path.isfile(valid) else None
        if content is None:
            content = self.textractor(path)

            # Normalize Windows line endings before collapsing blank lines
            content = re.sub(r"\r\n?", "\n", content)
            content = re.sub(r"\n{3,}", "\n\n", content)

        # Truncate content to max length
        return content[: self.maxlength]

    def text(self, path):
        """
        Reads a local text file.

        Args:
            path: file path

        Returns:
            file content or None for binary and HTML files, which use text extraction
        """

        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
        except UnicodeDecodeError:
            return None

        # Binary files
        if "\x00" in content:
            return None

        # HTML documents. Text extraction is used when there is no file to HTML backend to check with.
        html = self.textractor.html
        backend = html.backend if html else None

        return None if backend is None or backend.ishtml(path) else content
