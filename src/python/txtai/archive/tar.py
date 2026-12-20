"""
Tar module
"""

import os
import tarfile

from .compress import Compress


class Tar(Compress):
    """
    Tar compression
    """

    def __init__(self, compression=None):
        """
        Creates a new Tar instance.

        Args:
            compression: compression format to use when packing, infers using file extension if not provided
        """

        self.format = compression

    def pack(self, path, output):
        # Use compression format if provided, otherwise infer from output path
        compression = self.compression(self.format if self.format else output)

        with tarfile.open(output, f"w:{compression}" if compression else "w") as tar:
            tar.add(path, arcname=".")

    def unpack(self, path, output):
        # Use compression format if provided, otherwise infer from input path
        compression = self.compression(self.format if self.format else path)

        with tarfile.open(path, f"r:{compression}" if compression else "r") as tar:
            # Validate paths
            for member in tar.getmembers():
                fullpath = os.path.join(output, member.name)

                # Reject paths outside of base directory and links
                if not self.validate(output, fullpath) or member.issym() or member.islnk():
                    raise IOError(f"Invalid tar entry: {member.name}{'->' + member.linkname if member.linkname else ''}")

            # Unpack data. Apply default data filter to only allow basic TAR features.
            kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            tar.extractall(output, **kwargs)

    def compression(self, path):
        """
        Gets compression type for path.

        Args:
            path: path to file

        Returns:
            compression type
        """

        # Infer compression type from last path component. Limit to supported types.
        compression = path.lower().split(".")[-1]
        return compression if compression in ("bz2", "gz", "xz") else None
