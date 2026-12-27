"""
Bash imports
"""

import subprocess

from .base import Tool


class BashTool(Tool):
    """
    The BashTool runs a command through a subprocess. This tool only allows a small subset of commands.
    More can be added through configuration.
    """

    # pylint: disable=W0231
    def __init__(self, allowed=None, timeout=30):
        """
        Creates a BashTool.

        Args:
            allowed: list of allowed commands to run, has limited set of defaults which are a best effort not a sandbox
            timeout: maximum number of seconds to wait for a command to complete, defaults to 30, None disables the timeout
        """

        # Tool parameters
        self.name = "bash"
        self.description = "Implementation of a bash shell subprocess tool. Runs a shell command and returns the output."
        self.inputs = {
            "command": {"type": "array", "description": "Command to run. Follows Python subprocess.open pattern for command as a list of arguments."}
        }
        self.output = "any"

        # Default list of allowed commands
        self.allowed = allowed if allowed is not None else ["cat", "cut", "diff", "grep", "head", "ls", "tail"]

        # Maximum time to wait for a command, None waits indefinitely
        self.timeout = timeout

        # Validate parameters and initialize tool
        super().__init__()

    # pylint: disable=W0221
    def forward(self, command):
        """
        Runs a shell command as a subprocess.

        stdin is closed and a timeout is applied. Otherwise an allowed command called with no file arguments
        (i.e. `cat`) reads from stdin and blocks the agent indefinitely.

        Args:
            command: command arguments as a list

        Returns:
            command output, includes error messages
        """

        output = None
        if command and command[0] in self.allowed:
            try:
                # Combine stderr with stdout, otherwise a failed command looks the same as a command without output
                # Output isn't always valid UTF-8 (i.e. `head -c` can split a character), replace the bytes that can't be decoded
                output = subprocess.run(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                    stdin=subprocess.DEVNULL,
                    timeout=self.timeout,
                ).stdout
            except subprocess.TimeoutExpired:
                output = f"Command timed out after {self.timeout} seconds"

        return output
