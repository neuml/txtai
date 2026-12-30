"""
RabitQ module
"""

import math

# Conditional import
try:
    from rabitqlib import HnswIndex, IvfIndex
    from sklearn.cluster import KMeans

    RABITQ = True
except ImportError:
    RABITQ = False

from ..base import ANN

# Core library imports
from ...util import Library

library = Library()
np = library.numpy()


class RabitQ(ANN):
    """
    Builds an ANN index using the rabitqlib library (RaBitQ quantization).

    Only the native index is stored, as a single file. No vectors are kept outside of it. Both modes support append
    and delete natively. The native id of a row is its index id.
    """

    def __init__(self, config):
        super().__init__(config)

        if not RABITQ:
            raise ImportError('rabitqlib is not available - install "ann" extra to enable')

    def load(self, path):
        self.close()

        # Invalid modes raise ValueError before native code runs
        self.backend = IvfIndex.load(path) if self.mode() == "ivf" else HnswIndex.load(path)

    def index(self, embeddings):
        self.close()

        # Mode is validated before any state is stored
        mode = self.mode()

        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        rows = vectors.shape[0]

        # Quantization bits per dimension, validated by rabitqlib
        nbits = self.setting("nbits", 1)

        # Default clusters to 4 * sqrt(N), bounded to [1, N] so KMeans always fits
        clusters = self.setting("clusters", None)
        clusters = max(1, min(clusters if clusters else round(4 * math.sqrt(rows)), rows))

        cluster = KMeans(n_clusters=clusters, random_state=0, n_init=1).fit(vectors)
        centroids = np.ascontiguousarray(cluster.cluster_centers_, dtype=np.float32)
        clusterids = np.ascontiguousarray(cluster.labels_, dtype=np.uint32)

        dim = self.config["dimensions"]
        if mode == "ivf":
            backend = IvfIndex(dim, clusters, nbits=nbits, metric="ip")
            settings = {"mode": mode, "nbits": nbits, "clusters": clusters, "nprobe": self.setting("nprobe", self.nprobe(clusters))}
        else:
            backend = HnswIndex(
                dim,
                nbits=nbits,
                num_clusters=clusters,
                M=self.setting("m", 16),
                ef_construction=self.setting("efconstruction", 200),
                metric="ip",
                seed=self.setting("randomseed", 100),
            )
            settings = {
                "mode": mode,
                "nbits": nbits,
                "m": self.setting("m", 16),
                "efconstruction": self.setting("efconstruction", 200),
                "efsearch": self.setting("efsearch", None),
                "randomseed": self.setting("randomseed", 100),
            }

        # Capacity grows on add, so no row count is passed up front
        backend.set_centroids(centroids)
        backend.add(vectors, cluster_ids=clusterids)
        self.backend = backend

        # Add id offset and index build metadata
        self.config["offset"] = rows
        self.metadata(settings)

    def append(self, embeddings):
        # Native ids continue from the last row ever added
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.backend.add(embeddings)

        # Update id offset and index metadata
        self.config["offset"] = self.backend.num_stored_points
        self.metadata()

    def delete(self, ids):
        # Native remove hides rows from search. Unknown ids are silently ignored.
        ids = [uid for uid in ids if 0 <= uid < self.backend.num_stored_points]
        if ids:
            self.backend.remove(np.array(ids, dtype=np.int64))

    def search(self, queries, limit):
        # The native index requires a positive k
        if limit <= 0 or not self.count():
            return [[] for _ in queries]

        queries = np.ascontiguousarray(queries, dtype=np.float32)

        # The native index errors when k exceeds its row count
        k = min(limit, self.count())

        if self.mode() == "ivf":
            nprobe = self.setting("nprobe", self.nprobe(self.backend.num_clusters))
            ids, distances = self.backend.search(queries, k, nprobe)
        else:
            ids, distances = self.backend.search(queries, k, self.efsearch(k))

        # Map results to [(id, score)], dropping unfilled slots, which have an infinite distance
        return [
            [(int(uid), float(1.0 - dist)) for uid, dist in zip(uids, dists) if math.isfinite(dist)]
            for uids, dists in zip(ids.tolist(), distances.tolist())
        ]

    def count(self):
        return self.backend.num_points if self.backend is not None else 0

    def save(self, path):
        self.backend.save(path)

    def mode(self):
        """
        Returns the configured index mode.

        Returns:
            index mode, only "ivf" or "hnsw" are accepted
        """

        mode = self.setting("mode", "ivf")
        if mode not in ("ivf", "hnsw"):
            raise ValueError(f'Invalid RabitQ mode: {mode}. Supported modes are "ivf" and "hnsw".')

        return mode

    def nprobe(self, clusters):
        """
        Returns the default number of clusters to probe at search time.

        Args:
            clusters: number of IVF clusters

        Returns:
            default nprobe
        """

        return max(1, round(clusters / 16))

    def efsearch(self, limit):
        """
        Returns the hnsw search breadth. Deleted rows take slots in the native candidate list, so the breadth
        is scaled by the ratio of stored rows to live rows and clamped to the stored row count. The configured value
        is returned as is when no rows are deleted, when no live rows are left or when it isn't positive.

        Args:
            limit: maximum results

        Returns:
            search breadth, None selects the native default
        """

        efsearch = self.setting("efsearch", None)
        live, stored = self.backend.num_points, self.backend.num_stored_points

        # Nothing to scale without deleted rows or without live rows. Nonpositive values are passed to the native index unchanged.
        if live == stored or not live or (efsearch is not None and efsearch <= 0):
            return efsearch

        # The native default is max(limit, 64). Integer arithmetic rounds up without converting large values to float.
        return min(stored, -(-max(efsearch or 64, limit) * stored // live))
