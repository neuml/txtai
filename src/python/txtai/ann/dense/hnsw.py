"""
HNSW module
"""

# Conditional import
try:
    # pylint: disable=E0611
    from hnswlib import Index

    HNSWLIB = True
except ImportError:
    HNSWLIB = False

from ..base import ANN

# Core library imports
from ...util import Library

np = Library().numpy()


class HNSW(ANN):
    """
    Builds an ANN index using the hnswlib library.
    """

    def __init__(self, config):
        super().__init__(config)

        if not HNSWLIB:
            raise ImportError('HNSW is not available - install "ann" extra to enable')

        # Ids deleted from the index, tracked to support exact search fallback
        self.deleted = set()

    def load(self, path):
        # Load index
        self.backend = Index(dim=self.config["dimensions"], space=self.config["metric"])
        self.backend.load_index(path)

        # Default the delete counter for configurations that don't have it
        self.config["deletes"] = self.config.get("deletes", 0)

        # Deleted ids can't be recovered for an index saved after deletes were
        # made, only the count is stored. Mark them as unknown (None) in that case.
        self.deleted = set() if not self.config["deletes"] else None

    def index(self, embeddings):
        # Inner product is equal to cosine similarity on normalized vectors
        self.config["metric"] = "ip"

        # Lookup index settings
        efconstruction = self.setting("efconstruction", 200)
        m = self.setting("m", 16)
        seed = self.setting("randomseed", 100)

        # Create index
        self.backend = Index(dim=self.config["dimensions"], space=self.config["metric"])
        self.backend.init_index(max_elements=embeddings.shape[0], ef_construction=efconstruction, M=m, random_seed=seed)

        # Add items - position in embeddings is used as the id
        self.backend.add_items(embeddings, np.arange(embeddings.shape[0], dtype=np.int64))

        # Add id offset, delete counter and index build metadata
        self.config["offset"] = embeddings.shape[0]
        self.config["deletes"] = 0
        self.deleted = set()
        self.metadata({"efconstruction": efconstruction, "m": m, "seed": seed})

    def append(self, embeddings):
        new = embeddings.shape[0]

        # Resize index
        self.backend.resize_index(self.config["offset"] + new)

        # Append new ids - position in embeddings + existing offset is used as the id
        self.backend.add_items(embeddings, np.arange(self.config["offset"], self.config["offset"] + new, dtype=np.int64))

        # Update id offset and index metadata
        self.config["offset"] += new
        self.metadata()

    def delete(self, ids):
        # Mark elements as deleted to omit from search results
        for uid in ids:
            try:
                self.backend.mark_deleted(uid)
                self.config["deletes"] += 1

                if self.deleted is not None:
                    self.deleted.add(int(uid))
            except RuntimeError:
                # Ignore label not found error
                continue

    def search(self, queries, limit):
        # Set ef query param
        ef = self.setting("efsearch")
        if ef:
            self.backend.set_ef(ef)

        # Run the query, clamp k to the current element count as hnswlib errors when k exceeds it
        k = min(limit, self.count())
        try:
            ids, distances = self.backend.knn_query(queries, k=k)
        except RuntimeError:
            # The graph search can't always reach k elements: rows with no path
            # from the search entry point are never visited, so hnswlib raises
            # rather than return fewer than k results. Fall back to exact
            # scoring over the stored vectors so a limit at or above the
            # element count returns results instead of raising.
            ids, distances = self.exact(queries, k)

        # Map results to [(id, score)]
        results = []
        for x, distance in enumerate(distances):
            # Convert distances to similarity scores
            scores = [1 - d for d in distance.tolist()]

            # Build (id, score) tuples, convert np.int64 to python int
            results.append(list(zip(ids[x].tolist(), scores)))

        return results

    def exact(self, queries, k):
        """
        Searches with exact scoring over the stored vectors. Used as a fallback when the
        graph search can't reach k elements.

        Args:
            queries: queries array
            k: number of results to return per query

        Returns:
            (ids, distances) tuple in the same format as hnswlib knn_query
        """

        if self.deleted is None:
            # The deleted ids are unknown for this index (it was loaded after
            # deletes were saved), so exact scoring could return deleted rows.
            # Retry the graph search with a smaller k until it succeeds.
            while k > 1:
                k -= 1
                try:
                    return self.backend.knn_query(queries, k=k)
                except RuntimeError:
                    continue

            return self.backend.knn_query(queries, k=k)

        # Collect the live element ids and their stored vectors
        ids = [uid for uid in range(self.backend.get_current_count()) if uid not in self.deleted]
        elements = self.backend.get_items(ids)

        # Score every element against each query. The index space is inner product,
        # where the hnswlib distance is 1 - dot product.
        scores = elements @ np.asarray(queries).T

        # Take the top k elements per query, highest score first
        top = np.argsort(-scores, axis=0)[:k]

        # Build (ids, distances) arrays in the same format as knn_query
        ids = np.array(ids, dtype=np.int64)[top].T
        distances = (1 - np.take_along_axis(scores, top, axis=0)).T

        return ids, distances

    def count(self):
        return self.backend.get_current_count() - self.config["deletes"]

    def save(self, path):
        # Write index
        self.backend.save_index(path)
