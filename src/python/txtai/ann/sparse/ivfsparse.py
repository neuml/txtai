"""
IVFSparse module
"""

import math
import os

from multiprocessing.pool import ThreadPool

# Conditional import
try:
    from scipy.sparse import csr_matrix, vstack
    from scipy.sparse.linalg import norm
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.metrics import pairwise_distances_argmin_min
    from sklearn.utils.extmath import safe_sparse_dot

    IVFSPARSE = True
except ImportError:
    IVFSPARSE = False

from ...serialize import SerializeFactory
from ...util import Library, SparseArray
from ..base import ANN

# Core library imports
np = Library().numpy()


class IVFSparse(ANN):
    """
    Inverted file (IVF) index with flat vector file storage and sparse array support.

    IVFSparse builds an IVF index and enables approximate nearest neighbor (ANN) search.

    This index is modeled after Faiss and supports many of the same parameters.

    See this link for more: https://github.com/facebookresearch/faiss/wiki/Faster-search
    """

    # Budget one MiB of float32 scores per exact query batch
    maxscores = 256 * 1024

    def __init__(self, config):
        super().__init__(config)

        if not IVFSPARSE:
            raise ImportError('IVFSparse is not available - install "ann" extra to enable')

        # Cluster centroids, if computed
        self.centroids = None

        # Cluster id mapping
        self.ids = None

        # Cluster data blocks - can be a single block with no computed centroids
        self.blocks = None

        # Deleted ids
        self.deletes = None

    def index(self, embeddings):
        # Store data as float32
        embeddings = embeddings.astype(np.float32, copy=False)

        # Compute model training size
        train, sample = embeddings, self.setting("sample")
        if sample:
            # Get sample for training
            rng = np.random.default_rng(0)
            indices = sorted(rng.choice(train.shape[0], int(sample * train.shape[0]), replace=False, shuffle=False))
            train = train[indices]

        # Get number of clusters. Note that final number of clusters could be lower due to filtering duplicate centroids
        # and pruning of small clusters
        clusters = self.nlist(embeddings.shape[0], train.shape[0])

        # Build cluster centroids if approximate search is enabled
        # A single cluster performs exact search
        self.centroids = self.build(train, clusters) if clusters > 1 else None

        # Sort into clusters
        ids = self.aggregate(embeddings)

        # Prune small clusters (less than minpoints parameter) and rebuild
        indices = sorted(k for k, v in ids.items() if len(v) >= self.minpoints())
        if len(indices) > 0 and len(ids) > 1 and len(indices) != len(ids.keys()):
            self.centroids = self.centroids[indices]
            ids = self.aggregate(embeddings)

        # Sort clusters by id
        self.ids = dict(sorted(ids.items(), key=lambda x: x[0]))

        # Create cluster data blocks
        self.blocks = {k: embeddings[v] for k, v in self.ids.items()}

        # Calculate block max summary vectors and use as centroids
        self.centroids = vstack([csr_matrix(x.max(axis=0)) for x in self.blocks.values()]) if self.centroids is not None else None

        # Initialize deletes
        self.deletes = []

        # Add id offset and index build metadata
        self.config["offset"] = embeddings.shape[0]
        self.metadata({"clusters": len(self.blocks)})

    def append(self, embeddings):
        # Store data as float32
        embeddings = embeddings.astype(np.float32, copy=False)

        # Get offset
        offset = self.size()

        # Sort into clusters and merge
        clusters = self.aggregate(embeddings)
        for cluster, ids in clusters.items():
            # Add new ids
            self.ids[cluster].extend([x + offset for x in ids])

            # Add new data
            self.blocks[cluster] = vstack([self.blocks[cluster], embeddings[ids]])

        # Update block max summary vectors for clusters with new data
        if self.centroids is not None:
            rows, start = [], 0
            for cluster, ids in sorted(clusters.items()):
                if start < cluster:
                    rows.append(self.centroids[start:cluster])
                maximum = csr_matrix(embeddings[ids].max(axis=0))
                rows.append(self.centroids[cluster].maximum(maximum))
                start = cluster + 1
            if start < self.centroids.shape[0]:
                rows.append(self.centroids[start:])
            self.centroids = vstack(rows, format="csr")

        # Update id offset and index metadata
        self.config["offset"] += embeddings.shape[0]
        self.metadata()

    def delete(self, ids):
        # Set index ids as deleted, ignoring ids outside the array and ids already marked deleted
        # Ids are stored as int, the deletes list is serialized with msgpack
        size, deletes = self.size(), set(self.deletes)
        for x in ids:
            if 0 <= x < size and x not in deletes:
                self.deletes.append(int(x))
                deletes.add(int(x))

    def search(self, queries, limit):
        # Negative limits would index and slice from the end of the scores.
        if limit <= 0:
            return [[] for _ in range(queries.shape[0])]

        # Search with float32 queries
        queries = queries.astype(np.float32, copy=False)

        # Score up to eight queries together on the same block. Keep large blocks on the per-query path.
        if self.centroids is None and queries.ndim == 2 and queries.shape[0] > 1:
            batchsize = self.maxscores // max(1, self.blocks[0].shape[0])
            if batchsize > 1:
                return self.batchscan(csr_matrix(queries), limit, min(batchsize, 8))

        # Calculate number of threads using a thread batch size of 32
        threads = queries.shape[0] // 32
        threads = min(max(threads, 1), os.cpu_count())

        # Approximate search
        blockids = self.topn(queries, self.centroids, self.nprobe())[0] if self.centroids is not None else None

        scans = [(query, limit, blockids[i] if blockids is not None else None) for i, query in enumerate(queries)]
        if threads == 1:
            return [self.scan(*args) for args in scans]

        with ThreadPool(threads) as pool:
            return pool.starmap(self.scan, scans)

    def count(self):
        return self.size() - len(self.deletes)

    def load(self, path):
        # Create streaming serializer and limit read size to a byte at a time to ensure
        # only msgpack data is consumed
        serializer = SerializeFactory.create("msgpack", streaming=True, read_size=1)

        with open(path, "rb") as f:
            # Read header
            unpacker = serializer.loadstream(f)
            header = next(unpacker)

            # Read cluster centroids, if available
            self.centroids = SparseArray().load(f).astype(np.float32, copy=False) if header["centroids"] else None

            # Read cluster ids
            self.ids = dict(next(unpacker))

            # Read cluster data blocks
            self.blocks = {}
            for key in self.ids:
                self.blocks[key] = SparseArray().load(f).astype(np.float32, copy=False)

            # Read deletes
            self.deletes = next(unpacker)

    def save(self, path):
        # IVFSparse storage format:
        #    - header msgpack
        #    - centroids sparse array (optional based on header parameters)
        #    - cluster ids msgpack
        #    - cluster data blocks list of sparse arrays
        #    - deletes msgpack

        # Create message pack serializer
        serializer = SerializeFactory.create("msgpack")

        with open(path, "wb") as f:
            # Write header
            serializer.savestream({"centroids": self.centroids is not None, "count": self.count(), "blocks": len(self.blocks)}, f)

            # Write cluster centroids, if available
            if self.centroids is not None:
                SparseArray().save(f, self.centroids)

            # Write cluster id mapping
            serializer.savestream(list(self.ids.items()), f)

            # Write cluster data blocks
            for block in self.blocks.values():
                SparseArray().save(f, block)

            # Write deletes
            serializer.savestream(self.deletes, f)

    def build(self, train, clusters):
        """
        Builds a k-means cluster to calculate centroid points for aggregating data blocks.

        Args:
            train: training data
            clusters: number of clusters to create

        Returns:
            cluster centroids
        """

        # Select top n most important features that contribute to L2 vector norm.
        # nfeatures is opt-in: the full feature space is used when it isn't set.
        nfeatures = self.setting("nfeatures")
        data = train[:, np.argsort(-norm(train, axis=0))[:nfeatures]] if nfeatures else train

        # Cluster data using k-means
        kmeans = MiniBatchKMeans(n_clusters=clusters, random_state=0, n_init=5).fit(data)

        # Find closest points to each cluster center and use those as centroids
        indices, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, data, metric="l2")

        # Filter out duplicate centroids and return cluster centroids
        return train[np.unique(indices)]

    def aggregate(self, data):
        """
        Aggregates input data array into clusters. This method sorts each data element into the
        cluster with the highest L2 similarity centroid.

        Args:
            data: input data

        Returns:
            {cluster, ids}
        """

        # Exact search when only a single cluster
        if self.centroids is None:
            return {0: list(range(data.shape[0]))}

        # Map data to closest centroids
        indices, _ = pairwise_distances_argmin_min(data, self.centroids, metric="l2")

        # Sort into clusters
        ids = {}
        for x, cluster in enumerate(indices.tolist()):
            if cluster not in ids:
                ids[cluster] = []

            # Save id
            ids[cluster].append(x)

        return ids

    def topn(self, queries, data, limit, deletes=None):
        """
        Gets the top n most similar data elements for query.

        Args:
            queries: queries array
            data: data array
            limit: top n
            deletes: optional list of deletes to filter from results

        Returns:
            list of matching (indices, scores)
        """

        # Dot product similarity
        scores = safe_sparse_dot(queries, data.T, dense_output=True)

        # Exclude deleted rows from both ranking and the result limit
        if deletes is not None and len(deletes):
            scores[:, deletes] = -np.inf
            limit = min(limit, scores.shape[1] - len(deletes))

        # Get top n matching indices and scores
        indices = np.argpartition(-scores, limit if limit < scores.shape[1] else scores.shape[1] - 1)[:, :limit]
        scores = np.take_along_axis(scores, indices, axis=1)

        # argpartition doesn't order within the top n - sort each row by score descending
        order = np.argsort(-scores, axis=1)
        indices, scores = np.take_along_axis(indices, order, axis=1), np.take_along_axis(scores, order, axis=1)

        return indices, scores

    def batchscan(self, queries, limit, batchsize):
        """
        Scores exact queries in batches, resolving deleted positions once per search.

        Args:
            queries: sparse query matrix
            limit: maximum results per query
            batchsize: maximum queries per score matrix

        Returns:
            list of (id, score) results per query
        """

        ids, data = np.asarray(self.ids[0]), self.blocks[0]
        deletes = np.flatnonzero(np.isin(ids, self.deletes)) if self.deletes else None

        results = []
        for offset in range(0, queries.shape[0], batchsize):
            indices, scores = self.topn(queries[offset : offset + batchsize], data, limit, deletes)
            results.extend(list(zip(ids[index].tolist(), score.tolist())) for index, score in zip(indices, scores))

        return results

    def scan(self, query, limit, blockids):
        """
        Scans a list of blocks for top n ids that match query.

        Args:
            query: input query
            limit top n
            blockids: block ids to scan

        Returns:
            list of (id, scores)
        """

        if self.centroids is not None:
            # Stack into single ids list
            ids = np.concatenate([self.ids[x] for x in blockids if x in self.ids])

            # Stack data rows
            data = vstack([self.blocks[x] for x in blockids if x in self.blocks])
        else:
            # Exact search
            ids, data = np.array(self.ids[0]), self.blocks[0]

        # Get deletes
        deletes = np.argwhere(np.isin(ids, self.deletes)).ravel()

        # Calculate similarity
        indices, scores = self.topn(query, data, limit, deletes)
        indices, scores = indices[0], scores[0]

        # Map data ids and return
        return list(zip(ids[indices].tolist(), scores.tolist()))

    def nlist(self, count, train):
        """
        Calculates the number of clusters for this IVFSparse index. Note that the final number of clusters
        could be lower as duplicate cluster centroids are filtered out and the count is capped at the
        number of training rows.

        Args:
            count: initial dataset size
            train: number of rows used to train

        Returns:
            number of clusters
        """

        # Get data size
        default = 1 if count <= 5000 else self.cells(train)

        # Number of clusters to create, capped at the number of training rows
        return min(self.setting("nlist", default), max(train, 1))

    def nprobe(self):
        """
        Gets or derives the nprobe search parameter.

        Returns:
            nprobe setting
        """

        # Get size of embeddings index
        size = self.size()

        # Require at least one probe, a probe count of zero scans no blocks
        default = 6 if size <= 5000 else self.cells(size) // 16
        return max(1, self.setting("nprobe", default))

    def cells(self, count):
        """
        Calculates the number of IVF cells for an IVFSparse index.

        Args:
            count: number of rows

        Returns:
            number of IVF cells
        """

        # Calculate number of IVF cells where x = min(4 * sqrt(count), count / minpoints)
        return max(min(round(4 * math.sqrt(count)), int(count / self.minpoints())), 1)

    def size(self):
        """
        Gets the total size of this index including deletes.

        Returns:
            size
        """

        return sum(len(x) for x in self.ids.values())

    def minpoints(self):
        """
        Gets the minimum number of points per cluster.

        Returns:
            minimum points per cluster
        """

        # Minimum number of points per cluster
        # Match faiss default that requires at least 39 points per clusters
        return self.setting("minpoints", 39)
