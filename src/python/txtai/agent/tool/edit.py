"""
Edit imports
"""

import difflib

from .base import Tool


class EditTool(Tool):
    """
    The EditTool modifies content in a file.
    """

    # pylint: disable=W0231
    def __init__(self):
        """
        Creates an EditTool.
        """

        # Tool parameters
        self.name = "edit"
        self.description = "Implementation of a file edit tool. Makes in-place edits to content in a file."
        self.inputs = {
            "path": {"type": "string", "description": "Path of file to edit"},
            "search": {"type": "string", "description": "String to replace"},
            "replace": {"type": "string", "description": "Replacement string"},
        }
        self.output = "any"

        # Validate parameters and initialize tool
        super().__init__()

    # pylint: disable=W0221
    def forward(self, path, search, replace):
        """
        Modifies content in a file. Returns a diff of the changes, if any.

        Args:
            path: file to edit
            search: string to replace
            replace: replacement

        Returns:
            diff
        """

        # An empty search string matches between every character, which would insert replace throughout the file
        if not search:
            raise ValueError("search must be a non-empty string")

        content = None
        with open(path, "r", encoding="utf-8", newline="") as f:
            content = f.read()

        # Normalize both strings for CRLF files, even if a single-line search already matches.
        # In mixed files, prefer an exact match before trying the CRLF fallback.
        if "\r\n" in content and (search not in content or content.count("\n") == content.count("\r\n")):
            search, replace = (x.replace("\r\n", "\n").replace("\n", "\r\n") for x in (search, replace))

        # Make edits
        modified = content.replace(search, replace)
        if modified != content:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(modified)

        # Return diff of file edits
        return "".join(difflib.unified_diff(content.splitlines(True), modified.splitlines(True), path, path))
