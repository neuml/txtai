"""
NumPy module
"""

from ...serialize import SerializeFactory

from ..base import ANN

# Core library imports
from ...util import Library

library = Library()
np = library.numpy()
safetensors = library.safetensors()


class NumPy(ANN):
    """
    Builds an ANN index backed by a NumPy array.
    """

    # Target size in bytes for each XOR block
    hammingbatch = 256 * 1024

    def __init__(self, config):
        super().__init__(config)

        # Array function definitions
        self.all, self.cat, self.dot, self.zeros = np.all, np.concatenate, np.dot, np.zeros
        self.xor, self.clip, self.where = np.bitwise_xor, np.clip, np.where

        # Scalar quantization
        quantize = self.config.get("quantize")
        self.qbits = quantize if quantize and isinstance(quantize, int) and not isinstance(quantize, bool) else None

    def load(self, path):
        # Load array from file
        try:
            if self.setting("safetensors"):
                data = self.loadsafetensors(path).get("data")
            else:
                data = np.load(path, allow_pickle=False)

            self.backend = self.tensor(data)
        except ValueError:
            # Backwards compatible support for previously pickled data
            self.backend = self.tensor(SerializeFactory.create("pickle").load(path))

    def index(self, embeddings):
        # Create index
        self.backend = self.tensor(embeddings)

        # Add id offset and index build metadata
        self.config["offset"] = embeddings.shape[0]
        self.metadata(self.settings())

    def append(self, embeddings):
        # Append new data to array
        self.backend = self.cat((self.backend, self.tensor(embeddings)), axis=0)

        # Update id offset and index metadata
        self.config["offset"] += embeddings.shape[0]
        self.metadata()

    def delete(self, ids):
        # Ignore IDs outside the array; negative IDs must not wrap to live rows.
        ids = [x for x in ids if 0 <= x < self.backend.shape[0]]

        # Clear specified ids, zeros must match the array data type (e.g. uint8 for quantized data)
        self.backend[ids] = self.tensor(self.zeros((len(ids), self.backend.shape[1]), dtype=self.backend.dtype))

    def search(self, queries, limit):
        # Nonpositive limits have no matches and must not become negative slices.
        if limit <= 0:
            return [[] for _ in queries]

        if self.qbits:
            # Calculate hamming score for integer vectors
            scores = self.hammingscore(queries)
        else:
            # Dot product on normalized vectors is equal to cosine similarity
            scores = self.dot(self.tensor(queries), self.backend.T)

        # Rank deleted rows last. They have a dot product of 0, so there is no need to check when enough rows are above 0.
        if self.qbits or ((scores > 0).sum(1) < limit).any():
            scores[:, self.deleted(scores)] = -np.inf

        # Get topn ids
        ids = self.topn(scores, limit)

        # Map results to [(id, score)]
        results = []
        for x, score in enumerate(scores):
            # Add results, deleted rows are not returned
            results.append([(i, s) for i, s in zip(ids[x].tolist(), score[ids[x]].tolist()) if s != -np.inf])

        return results

    def count(self):
        # Count nonzero rows without copying the live vectors
        return self.backend.any(1).sum().item()

    def save(self, path):
        # Save array to file. Use stream to prevent ".npy" suffix being added.
        if self.setting("safetensors"):
            self.savesafetensors({"data": self.numpy(self.backend)}, path)
        else:
            with open(path, "wb") as handle:
                np.save(handle, self.numpy(self.backend), allow_pickle=False)

    def deleted(self, scores):
        """
        Gets the ids of deleted (all-zero) rows.

        Args:
            scores: scores array of shape (queries, rows)

        Returns:
            deleted row ids
        """

        # Hamming scores deleted rows nonzero, check all rows
        if self.qbits:
            return self.where(self.all(self.backend == 0, axis=1))[0]

        # Deleted rows always have a dot product of 0, only check those rows
        ids = self.where((scores == 0).any(0))[0]
        return ids[self.all(self.backend[ids] == 0, axis=1)]

    def topn(self, scores, limit):
        """
        Gets the ids of the top scores for each row, ordered from highest to lowest score. This partitions
        the scores and only sorts the topn candidates rather than sorting every score.

        Args:
            scores: scores array of shape (queries, rows)
            limit: maximum number of ids per row

        Returns:
            topn ids for each row
        """

        # Sort all scores when partitioning isn't possible
        if not 0 < limit < scores.shape[1]:
            return np.argsort(-scores)[:, :limit]

        # Partition to find the topn candidates, then sort only those candidates
        ids = np.argpartition(-scores, limit - 1, axis=1)[:, :limit]
        order = np.argsort(-np.take_along_axis(scores, ids, axis=1), axis=1)

        return np.take_along_axis(ids, order, axis=1)

    def tensor(self, array):
        """
        Handles backend-specific code such as loading to a GPU device.

        Args:
            array: data array

        Returns:
            array with backend-specific logic applied
        """

        return array

    def numpy(self, array):
        """
        Handles backend-specific code to convert an array to numpy

        Args:
            array: data array

        Returns:
            numpy array
        """

        return array

    def totype(self, array, dtype):
        """
        Casts array to dtype.

        Args:
            array: input array
            dtype: dtype

        Returns:
            array cast as dtype
        """

        return np.int64(array) if dtype == np.int64 else array

    def settings(self):
        """
        Returns settings for this array.

        Returns:
            dict
        """

        return {"numpy": np.__version__}

    def loadsafetensors(self, path):
        """
        Loads data from a safetensors file.

        Args:
            path: path to safetensors file

        Returns:
            dict with metadata + tensors
        """

        # Merge metadata and tensors into single dictionary
        with safetensors.safe_open(path, framework="np") as f:
            return {**(f.metadata() if f.metadata() else {}), **{k: f.get_tensor(k) for k in f.keys()}}

    def savesafetensors(self, data, path, metadata=None):
        """
        Saves data and metadata to a safetensors file.

        Args:
            data: tensors to save
            path: output file
            metadata: additional metadata to save
        """

        safetensors.numpy.save_file(data, path, metadata)

    def hammingscore(self, queries):
        """
        Calculates the fraction of matching bits for each query and index row.

        Args:
            queries: packed query vectors

        Returns:
            Hamming similarity scores
        """

        queries = self.tensor(queries[:, None])
        table = self.bittable(queries)

        shape = (len(queries), len(self.backend))
        if isinstance(self.backend, np.ndarray):
            distances = np.empty(shape, dtype=np.int64)
        else:
            # Torch's lookup table already has the required dtype and device.
            distances = table.new_empty(shape)

        for batch, rows in self.hammingblocks(len(queries)):
            delta = self.xor(queries[batch], self.backend[rows])
            distances[batch, rows] = self.bitcount(delta, table).sum(axis=-1)

        bits = self.config["dimensions"] * 8
        return self.clip(1.0 - distances / bits, 0.0, 1.0)

    def hammingblocks(self, count):
        """
        Splits the queries and index rows into blocks of complete packed vectors.

        Args:
            count: number of queries

        Returns:
            generator of (query slice, row slice) pairs for each XOR block
        """

        rows, width = self.backend.shape
        if not count or not rows:
            return

        # Each query-row pair needs one packed vector. Keep the queries together when possible.
        capacity = max(1, self.hammingbatch // max(1, width))
        querysize = min(count, capacity)
        rowsize = capacity // querysize

        for query in range(0, count, querysize):
            for row in range(0, rows, rowsize):
                yield slice(query, query + querysize), slice(row, row + rowsize)

    def bittable(self, queries):
        """
        Builds a lookup table with the number of set bits in each possible byte.

        Args:
            queries: packed query vectors

        Returns:
            array of 256 int64 counts or None when NumPy can count bits directly
        """

        if hasattr(np, "bitwise_count") and queries.dtype == self.backend.dtype == np.uint8:
            return None

        return self.tensor(np.array([x.bit_count() for x in range(256)], dtype=np.int64))

    def bitcount(self, delta, table):
        """
        Counts the differing bits in each byte of an XOR block.

        Args:
            delta: XOR of the packed queries and index rows
            table: byte lookup table or None to count bits in place

        Returns:
            bit counts with the same shape as delta
        """

        if table is None:
            return np.bitwise_count(delta, out=delta)

        return table[self.totype(delta, np.int64)]
