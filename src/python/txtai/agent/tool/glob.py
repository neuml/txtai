"""
Glob imports
"""

import glob as g
import os

from .base import Tool


class GlobTool(Tool):
    """
    The GlobTool finds matching file patterns.
    """

    # pylint: disable=W0231
    def __init__(self):
        """
        Creates a GlobTool.
        """

        # Tool parameters
        self.name = "glob"
        self.description = "Implementation of a glob tool. Finds files that match glob patterns."
        self.inputs = {
            "files": {"type": "string", "description": "File or file glob pattern to search"},
        }
        self.output = "any"

        # Validate parameters and initialize tool
        super().__init__()

    # pylint: disable=W0221
    def forward(self, files):
        """
        Lists files matching a glob pattern

        Args:
            files: files glob pattern

        Returns:
            list of matching files
        """

        # Escape existing paths since names can have glob characters (i.e. [id].vue). Everything else is a glob pattern.
        if os.path.exists(files):
            files = os.path.join(g.escape(files), "*") if os.path.isdir(files) else g.escape(files)

        # Iterate over each found file
        return g.glob(files, recursive=True)
