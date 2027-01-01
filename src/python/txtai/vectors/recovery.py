"""
Recovery module
"""

import os
import shutil


class Recovery:
    """
    Vector embeddings recovery. Streams embeddings from a checkpoint file, verifying each batch
    against an optional companion checksum file before trusting it.
    """

    def __init__(self, checkpoint, vectorsid, load):
        """
        Creates a Recovery instance.

        Args:
            checkpoint: checkpoint directory
            vectorsid: vectors uid for current configuration
            load: load embeddings method
        """

        self.spool, self.path = None, None
        self.checksums, self.checksumspath = None, None
        self.load = load

        # Get unique file id
        path = f"{checkpoint}/{vectorsid}"
        if os.path.exists(path):
            # Generate recovery path
            self.path = f"{checkpoint}/recovery"

            # Copy current checkpoint to recovery
            shutil.copyfile(path, self.path)

            # Open file and return
            # pylint: disable=R1732
            self.spool = open(self.path, "rb")

            # Checksums are optional - a checkpoint from before this file existed has none, so its
            # batches are trusted without verification
            checksumspath = f"{checkpoint}/{vectorsid}.checksums"
            if os.path.exists(checksumspath):
                self.checksumspath = f"{checkpoint}/recovery.checksums"
                shutil.copyfile(checksumspath, self.checksumspath)

                # pylint: disable=R1732
                self.checksums = open(self.checksumspath, encoding="utf-8")

    def __call__(self, checksum):
        """
        Reads and returns the next batch of embeddings. When a checksums file is present, the batch is
        only returned once its recorded checksum matches the checksum of the batch about to be built.

        Args:
            checksum: checksum for the batch about to be built, used to confirm the recovered batch's
                      ids and content weren't changed since the checkpoint was written

        Returns
            batch of embeddings, or None if unavailable or the checkpoint no longer lines up
        """

        if not self.spool:
            return None

        try:
            if self.checksums:
                line = self.checksums.readline()
                if not line:
                    raise EOFError

                if line.strip() != checksum:
                    # The document stream no longer lines up with the checkpoint, either a different
                    # document (id) or the same id with changed content (checksum). Every later batch
                    # position is unreliable too once this happens, so stop trusting the recovery file
                    # for the rest of this run.
                    self.cleanup()
                    return None

            return self.load(self.spool)
        except (EOFError, ValueError):
            # End of spool file or incomplete array, cleanup
            self.cleanup()
            return None

    def cleanup(self):
        """
        Closes and removes the recovery spool and checksums files.
        """

        if self.spool:
            self.spool.close()
            os.remove(self.path)

        if self.checksums:
            self.checksums.close()
            os.remove(self.checksumspath)

        self.spool, self.path = None, None
        self.checksums, self.checksumspath = None, None
