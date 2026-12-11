"""
Zip module
"""

import os

from zipfile import ZipFile, ZIP_DEFLATED

from .compress import Compress


class Zip(Compress):
    """
    Zip compression
    """

    def pack(self, path, output):
        with ZipFile(output, "w", ZIP_DEFLATED) as zfile:
            for root, _, files in sorted(os.walk(path)):
                for f in files:
                    # Generate archive name with relative path, if necessary
                    name = os.path.join(os.path.relpath(root, path), f)

                    # Write file to zip
                    zfile.write(os.path.join(root, f), arcname=name)

    def unpack(self, path, output):
        with ZipFile(path, "r") as zfile:
            # Validate paths
            for name in zfile.namelist():
                fullpath = os.path.join(output, name)
                if not self.validate(output, fullpath):
                    raise IOError(f"Invalid zip entry: {name}")

            # Unpack data
            zfile.extractall(output)
