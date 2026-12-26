"""
Documents module
"""

import os
import tempfile

from ...serialize import SerializeFactory


class Documents:
    """
    Streams documents to temporary storage. Allows queuing large volumes of content for later indexing.
    """

    def __init__(self):
        """
        Creates a new documents stream.
        """

        self.documents = None
        self.batch = 0
        self.size = 0

        # Pickle serialization - local temporary data
        self.serializer = SerializeFactory.create("pickle", allowpickle=True)

    def __len__(self):
        """
        Returns total number of queued documents.
        """

        return self.size

    def __iter__(self):
        """
        Streams all queued documents.
        """

        if self.documents:
            # Close streaming file
            self.documents.close()

            # Open stream file
            with open(self.documents.name, "rb") as queue:
                # Read each batch
                for _ in range(self.batch):
                    documents = self.serializer.loadstream(queue)

                    # Yield each document
                    yield from documents

    def add(self, documents):
        """
        Adds a batch of documents for indexing.

        Args:
            documents: list of (id, data, tag) tuples

        Returns:
            documents
        """

        # Create documents file if not already open
        # pylint: disable=R1732
        if not self.documents:
            self.documents = tempfile.NamedTemporaryFile(mode="wb", suffix=".docs", delete=False)

        # Reading documents closes the file, open it again to add to the queued batches
        elif self.documents.closed:
            self.documents = open(self.documents.name, "ab")

        # Add batch
        self.serializer.savestream(documents, self.documents)
        self.batch += 1
        self.size += len(documents)

        return documents

    def close(self):
        """
        Closes and resets this instance. New sets of documents can be added with additional calls to add.
        """

        # Close and cleanup stream file
        if self.documents:
            self.documents.close()
            os.remove(self.documents.name)

        # Reset document parameters
        self.documents = None
        self.batch = 0
        self.size = 0
