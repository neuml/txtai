"""
Skill imports
"""

import re

from .base import Tool

# Core library imports
from ...util import Library

yaml = Library().yaml()


class SkillTool(Tool):
    """
    A SkillTool loads a skill.md file.
    """

    # pylint: disable=W0231
    def __init__(self, path):
        """
        Creates a SkillTool.

        Args:
            path: skill file path
        """

        # Load skill.md
        metadata, content = self.load(path)

        # Tool parameters
        self.name = metadata["name"]
        self.description = metadata["description"]
        self.inputs = {"request": {"type": "string", "description": "The user requested action"}}
        self.output = "any"
        self.target = content

        # Validate parameters and initialize tool
        super().__init__()

    # pylint: disable=W0221
    def forward(self, request):
        """
        Searches the skill markdown for the best answer.

        Args:
            request: user request

        Returns:
            result
        """

        return f"""Given the request {request}, find the best answer using the content below.

{self.target}
"""

    def load(self, path):
        """
        Loads a skill.md file.

        Args:
            path: path to skill.md

        Returns:
            metadata, content
        """

        # Read file content
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        # Stores frontmatter metadata, if any
        metadata = {}

        # Match YAML frontmatter bounded by standalone "---" lines
        match = re.match(r"\A---[ \t]*\r?\n(.*?)^---[ \t]*(?:\r?\n|\Z)", content, re.DOTALL | re.MULTILINE)
        if match:
            metadata = yaml.safe_load(match.group(1)) or {}
            content = content[match.end() :]

        # Return parsed metadata and content
        return metadata, content
