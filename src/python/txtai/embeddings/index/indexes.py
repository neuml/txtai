"""
Indexes module
"""

import os

from .documents import Documents


class Indexes:
    """
    Manages a collection of subindexes for an embeddings instance.
    """

    def __init__(self, embeddings, indexes):
        """
        Creates a new indexes instance.

        Args:
            embeddings: embeddings instance
            indexes: dict of subindexes to add
        """

        self.embeddings = embeddings
        self.indexes = indexes

        self.documents = None
        self.checkpoint = None

        # Transform columns
        columns = embeddings.config.get("columns", {})
        self.text = columns.get("text", "text")
        self.object = columns.get("object", "object")

    def __contains__(self, name):
        """
        Returns True if name is in this instance, False otherwise.

        Returns:
            True if name is in this instance, False otherwise
        """

        return name in self.indexes

    def __getitem__(self, name):
        """
        Looks up an index by name.

        Args:
            name: index name

        Returns:
            index
        """

        return self.indexes[name]

    def __getattr__(self, name):
        """
        Looks up an index by attribute name.

        Args:
            name: index name

        Returns:
            index
        """

        try:
            return self.indexes[name]
        except Exception as e:
            raise AttributeError(e) from e

    def default(self):
        """
        Gets the default/first index.

        Returns:
            default index
        """

        return list(self.indexes.keys())[0]

    def findmodel(self, index=None):
        """
        Finds a vector model. If index is empty, the first vector model is returned.

        Args:
            index: index name to match

        Returns:
            Vectors
        """

        # Find vector model
        matches = [self.indexes[index].findmodel()] if index else [index.findmodel() for index in self.indexes.values() if index.findmodel()]
        return matches[0] if matches else None

    def insert(self, documents, index=None, checkpoint=None):
        """
        Inserts a batch of documents into each subindex.

        Args:
            documents: list of (id, data, tags)
            index: indexid offset
            checkpoint: optional checkpoint directory, enables indexing restart
        """

        # Create documents file if not already open
        if self.documents is None:
            self.documents = Documents()
            self.checkpoint = checkpoint

        # Check if top-level indexing is enabled for this embeddings instance. Checked here since load() creates
        # subindexes before the vector model.
        indexing = self.embeddings.model or self.embeddings.scoring or self.embeddings.multivector

        # Create batch containing documents added to parent index
        batch = []
        for _, document, _ in documents:
            # Add to documents collection if text or object field is set
            if isinstance(document, dict):
                parent = document[self.text] if document.get(self.text) is not None else document.get(self.object)
            else:
                parent = document

            # Add if field is available or top-level indexing is disabled
            if parent is not None or not indexing:
                batch.append((index, document, None))
                index += 1

        # Add filtered documents batch
        self.documents.add(batch)

    def implements(self, method):
        """
        Checks that each subindex ANN implements method. Raises an error if any don't.

        Args:
            method: ANN method name
        """

        for index in self.indexes.values():
            if index.ann:
                index.ann.implements(method)

    def delete(self, ids):
        """
        Deletes ids from each subindex.

        Args:
            ids: list of ids to delete
        """

        for index in self.indexes.values():
            index.delete(ids)

    def index(self):
        """
        Builds each subindex.
        """

        if self.documents is not None:
            for name, index in self.indexes.items():
                index.index(self.documents, checkpoint=f"{self.checkpoint}/{name}" if self.checkpoint else None)

            # Reset document stream
            self.documents.close()
            self.documents = None
            self.checkpoint = None

    def upsert(self):
        """
        Runs upsert for each subindex.
        """

        if self.documents is not None:
            for index in self.indexes.values():
                index.upsert(self.documents)

            # Reset document stream
            self.documents.close()
            self.documents = None

    def load(self, path):
        """
        Loads each subindex from path.

        Args:
            path: directory path to load subindexes
        """

        for name, index in self.indexes.items():
            # Load subindex if it exists, subindexes aren't required to have data
            directory = os.path.join(path, name)
            if index.exists(directory):
                # Functions are saved as strings, pass the configured transform as a config override
                transform = (index.config or {}).get("transform")
                index.load(directory, config={"transform": transform} if transform else None)

    def save(self, path):
        """
        Saves each subindex to path.

        Args:
            path: directory path to save subindexes
        """

        for name, index in self.indexes.items():
            index.save(os.path.join(path, name))

    def close(self):
        """
        Close and free resources used by this instance.
        """

        for index in self.indexes.values():
            index.close()
