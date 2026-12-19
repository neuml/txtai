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

    # Each packed byte needs two int64 values during the bit count (16 MiB per block).
    hammingbatch = 1 << 20

    def __init__(self, config):
        super().__init__(config)

        # Array function definitions
        self.all, self.cat, self.dot, self.zeros = np.all, np.concatenate, np.dot, np.zeros
        self.xor, self.clip = np.bitwise_xor, np.clip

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

            # Zero out deleted (all-zero) rows. Unlike dot product, hamming scores them nonzero,
            # so they'd otherwise pass the caller's score > 0 filter and resurface in results.
            scores[:, self.all(self.backend == 0, axis=1)] = 0
        else:
            # Dot product on normalized vectors is equal to cosine similarity
            scores = self.dot(self.tensor(queries), self.backend.T)

        # Get topn ids
        ids = self.topn(scores, limit)

        # Map results to [(id, score)]
        results = []
        for x, score in enumerate(scores):
            # Add results
            results.append(list(zip(ids[x].tolist(), score[ids[x]].tolist())))

        return results

    def count(self):
        # Get count of non-zero rows (ignores deleted rows)
        return self.backend[~self.all(self.backend == 0, axis=1)].shape[0]

    def save(self, path):
        # Save array to file. Use stream to prevent ".npy" suffix being added.
        if self.setting("safetensors"):
            self.savesafetensors({"data": self.numpy(self.backend)}, path)
        else:
            with open(path, "wb") as handle:
                np.save(handle, self.numpy(self.backend), allow_pickle=False)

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
        Calculates a hamming distance score.

        This is defined as:

            score = 1.0 - (hamming distance / total number of bits)

        Args:
            queries: queries array

        Returns:
            scores
        """

        # Count the set bits in each possible byte once per search.
        table = self.tensor(np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1, dtype=np.int64))
        queries = self.tensor(queries)
        count, rows = len(queries), len(self.backend)

        # Keep complete vectors together, even when a single vector exceeds the target.
        pairs = max(1, self.hammingbatch // max(1, self.backend.shape[1]))
        if count * rows <= pairs:
            distances = self.hammingdistance(queries, self.backend, table)
        else:
            # Reduce each block before moving to the next. Only the distances need
            # to span the full index so topn can rank all candidates together.
            distances = self.emptydistances(count, rows)
            batch = min(count, pairs)
            step = pairs // batch
            for start in range(0, count, batch):
                for offset in range(0, rows, step):
                    distances[start : start + batch, offset : offset + step] = self.hammingdistance(
                        queries[start : start + batch], self.backend[offset : offset + step], table
                    )

        return self.clip(1.0 - (distances / (self.config["dimensions"] * 8)), 0.0, 1.0)

    def emptydistances(self, count, rows):
        """
        Allocates the Hamming distance matrix on the backend device.

        Args:
            count: number of queries
            rows: number of indexed vectors

        Returns:
            Uninitialized integer distance matrix
        """

        return np.empty((count, rows), dtype=np.int64)

    def hammingdistance(self, queries, vectors, table):
        """
        Counts differing bits for a block of packed vectors.

        Args:
            queries: query vectors
            vectors: indexed vectors
            table: number of set bits for each byte value

        Returns:
            Pairwise Hamming distances
        """

        delta = self.xor(queries[:, None], vectors)
        return table[self.totype(delta, np.int64)].sum(axis=2)
