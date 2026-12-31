"""
NumPy multi-vector module
"""

from ..pipeline import LateEncoder
from ..util import Library

from .base import MultiVector

library = Library()
np, torch, safetensors = library.numpy(), library.torch(), library.safetensors()


class NumPy(MultiVector):
    """
    Stores token rows as per-row symmetric int8 with one fp16 scale per row.
    Int64 offsets mark where each document's token rows start and end.
    """

    # Maximum candidate documents scored in one batch
    batchsize = 128

    def __init__(self, embeddings, config):
        """
        Creates a store with its own late interaction encoder.

        Args:
            embeddings: owning embeddings instance
            config: late encoder configuration
        """

        super().__init__(embeddings, config)

        # Component settings are not late encoder arguments
        self.encoder = LateEncoder(**{key: value for key, value in config.items() if key not in ("backend", "columns")})

        # Array function definitions
        self.empty, self.promote = np.empty, np.result_type

        # Initialize token arrays and document row boundaries
        self.tokens = self.tensor(np.empty((0, 0), dtype=np.int8))
        self.scales = self.tensor(np.empty(0, dtype=np.float16))
        self.offsets = np.zeros(1, dtype=np.int64)
        self.buffers = {}

    def insert(self, documents, index):
        """
        Encodes documents at their internal ANN index ids.

        Args:
            documents: list of (id, data, tags)
            index: internal indexid offset
        """

        # Select documents yielded for vectorization
        batch = []
        for _, document, _ in documents:
            if isinstance(document, dict):
                field = self.text if document.get(self.text) is not None else self.object
                document = document.get(field)
            if document is not None:
                if isinstance(document, list):
                    document = " ".join(document)

                # Non-text objects occupy an empty token slot
                batch.append(document if isinstance(document, str) else None)

        # Encode text and collect quantized rows for this batch
        texts = [text for text in batch if text is not None]
        vectors = iter(())
        if texts:
            vectors = iter(self.encoder.encode(texts, "data").detach().cpu().numpy())
        tokens, scales, offsets = [], [], [int(self.offsets[-1])]
        for text in batch:
            count = 0
            if text is not None:
                rows = next(vectors)
                rows = rows[np.abs(rows).sum(axis=-1) > 0]
                absmax = np.maximum(np.abs(rows).max(axis=1), 1e-12)
                tokens.append(np.clip(np.rint(rows / absmax[:, None] * 127), -127, 127).astype(np.int8))
                scales.append(absmax.astype(np.float16))
                count = len(rows)
            offsets.append(offsets[-1] + count)

        # Append batch rows into buffers and publish populated views
        if tokens:
            self.tokens = self.extendrows("tokens", np.concatenate(tokens))
            self.scales = self.extendrows("scales", np.concatenate(scales))

        # Preserve empty slots for preceding non-text objects
        padding = np.full(index + 1 - len(self.offsets), self.offsets[-1], dtype=np.int64)
        values = np.concatenate((padding, np.asarray(offsets[1:], dtype=np.int64)))
        self.offsets = self.extendrows("offsets", values)

    def extendrows(self, name, values):
        """
        Appends values to an owned buffer and publishes its populated view.

        Args:
            name: array attribute to extend
            values: batch values to append

        Returns:
            populated view of the buffer
        """

        # Match concatenate's shape and dtype
        values, empty, promote = (values, np.empty, np.result_type) if name == "offsets" else (self.tensor(values), self.empty, self.promote)
        array = getattr(self, name)
        if name == "tokens" and array.shape[1] == 0:
            array = values[:0]
        if array.shape[1:] != values.shape[1:]:
            raise ValueError("Batch trailing shape differs from stored rows")
        dtype = promote(array.dtype, values.dtype)

        # Reuse only the published view or copy into the next capacity step
        published, buffer = self.buffers.get(name, (None, array))
        size = len(array) + len(values)
        if array is not published or size > len(buffer) or buffer.dtype != dtype:
            buffer = empty((max(size, 2 * len(array)), *values.shape[1:]), dtype=dtype)
            buffer[: len(array)] = array
        buffer[len(array) : size] = values
        self.buffers[name] = (buffer[:size], buffer)
        return self.buffers[name][0]

    def delete(self, ids):
        """
        Removes token rows while retaining internal ANN id slots.

        Args:
            ids: internal index ids to delete
        """

        # Mark deleted row ranges and clear their document counts
        counts = np.diff(self.offsets)
        keep = np.ones(len(self.tokens), dtype=bool)
        for index in set(ids):
            start, end = self.offsets[index : index + 2]
            keep[start:end] = False
            counts[index] = 0

        # Compact each array and recompute document boundaries once
        keep = self.tensor(keep)
        self.tokens = self.tokens[keep]
        self.scales = self.scales[keep]
        self.offsets = self.offsets.copy()
        self.offsets[1:] = np.cumsum(counts)
        self.buffers.clear()

    def score(self, query, ids, limit=None):
        """
        Scores a query against supplied external candidate ids.
        Unknown, deleted and non-text ids are omitted.

        Args:
            query: query text
            ids: external candidate ids
            limit: maximum comparisons to return, defaults to all

        Returns:
            list of (id, score) sorted descending
        """

        # Resolve supplied external ids to nonempty internal slots
        ids = list(ids)
        if not ids:
            return []

        embeddings = self.embeddings
        if embeddings.database:
            candidates = embeddings.database.ids(ids)
        else:
            ids = set(ids)
            candidates = [(index, uid) for index, uid in enumerate(embeddings.ids) if uid is not None and uid in ids]
        candidates = [(index, uid) for index, uid in candidates if self.offsets[index + 1] > self.offsets[index]]
        if not candidates:
            return []

        queries = self.encoder.encode([query], "query")
        indices = [index for index, _ in candidates]
        if len(indices) <= self.batchsize:
            ranked = self.encoder.score(queries, self.unpack(indices, queries), limit)[0]
        else:
            # Rank scalar scores in the original candidate order to preserve tie selection at the cutoff.
            scores = []
            for offset in range(0, len(indices), self.batchsize):
                batch = indices[offset : offset + self.batchsize]
                scores.append(self.encoder.maxsim(queries, self.unpack(batch, queries)))

            ranked = self.encoder.rank(np.concatenate(scores, axis=1), limit)[0]

        return [(candidates[index][1], score) for index, score in ranked]

    def search(self, query, limit=None):
        """
        Computes exact MaxSim over all documents with stored rows.
        Scores batches of documents and merges their top results.

        Args:
            query: query text
            limit: maximum results to return, defaults to all

        Returns:
            list of (id, score) sorted descending
        """

        scores = self.batchsearch([query], limit)[0]
        if not scores:
            return []

        embeddings = self.embeddings
        if embeddings.database:
            return [(row["id"], row["score"]) for row in embeddings.database.search("", [scores])]
        return [(embeddings.ids[index], score) for index, score in scores if embeddings.ids[index] is not None]

    def batchsearch(self, queries, limit=None):
        """
        Computes exact MaxSim in shared document batches for several queries.

        Args:
            queries: list of query texts
            limit: maximum results per query, defaults to all

        Returns:
            list of (index id, score) per query sorted descending
        """

        if len(self.tokens) == 0 or not queries or (limit is not None and limit <= 0):
            return [[] for _ in queries]

        # Encode queries and drop padded query tokens
        queries = self.encoder.flatten(self.encoder.encode(queries, "query"))

        # Skip empty document slots, rows of the remaining documents are contiguous
        indices = np.flatnonzero(np.diff(self.offsets))
        offsets = np.append(self.offsets[indices], self.offsets[-1])

        scores, positions = [], []
        for start, end in self.batches(offsets, self.encoder.scansize // max(queries[0].shape)):
            batch = self.interact(queries, offsets[start : end + 1])
            scores.append(batch)
            positions.append(torch.arange(start, end, device=batch.device).expand(len(batch), -1))

            # Merge with the top results of prior batches
            if limit:
                scores, positions = self.merge(scores, positions, limit)

        scores, positions = torch.cat(scores, dim=1).cpu().numpy(), torch.cat(positions, dim=1).cpu().numpy()
        results = self.encoder.rank(scores, limit)
        return [[(int(indices[positions[x, index]]), score) for index, score in result] for x, result in enumerate(results)]

    def batches(self, offsets, rows):
        """
        Splits documents into batches limited by padded rows. A batch has at least one document.

        Args:
            offsets: row boundaries of nonempty documents
            rows: maximum padded rows per batch

        Returns:
            iterator of (start, end) document positions
        """

        lengths, start = np.diff(offsets), 0
        while start < len(lengths):
            # Limit by stored rows first, then by rows padded to the longest document
            end = max(np.searchsorted(offsets, offsets[start] + rows, side="right") - 1, start + 1)
            padded = np.maximum.accumulate(lengths[start:end]) * np.arange(1, end - start + 1)
            end = start + max(int(np.searchsorted(padded, rows, side="right")), 1)

            yield start, end
            start = end

    def interact(self, queries, offsets):
        """
        Computes MaxSim for a batch of contiguous documents.

        Args:
            queries: flattened queries
            offsets: row boundaries of the documents

        Returns:
            score tensor with one row per query and one column per document
        """

        # Scale similarities instead of dequantizing each row
        first, last = offsets[0], offsets[-1]
        data = torch.as_tensor(self.tokens[first:last]).to(queries[0])
        scales = torch.as_tensor(self.scales[first:last]).to(queries[0]) / 127
        return self.encoder.interact(queries, data, torch.from_numpy(offsets - first), scales)

    def merge(self, scores, positions, limit):
        """
        Merges batch results into the top results for each query.

        Args:
            scores: list of score tensors
            positions: list of document position tensors
            limit: maximum results per query

        Returns:
            (scores, positions) as single element lists
        """

        top = torch.cat(scores, dim=1)
        top = top.topk(min(limit, top.shape[1]))
        return [top.values], [torch.cat(positions, dim=1).gather(1, top.indices)]

    def unpack(self, indices, queries):
        """
        Dequantizes a batch of stored documents, padding only to its longest document.

        Args:
            indices: nonempty internal document slots
            queries: query tensor providing the target device and dtype

        Returns:
            padded document token tensor
        """

        counts = [self.offsets[index + 1] - self.offsets[index] for index in indices]
        data = np.zeros((len(indices), max(counts), self.tokens.shape[1]), dtype=np.float32)
        for position, index in enumerate(indices):
            start, end = self.offsets[index : index + 2]
            rows = self.tokens[start:end].astype(np.float32)
            scales = self.scales[start:end].astype(np.float32)
            data[position, : end - start] = rows * (scales[:, None] / 127)

        return torch.from_numpy(data).to(queries)

    def save(self, path):
        """
        Saves contiguous arrays to one safetensors file.

        Args:
            path: output file path
        """

        safetensors.numpy.save_file(
            {
                "tokens": np.ascontiguousarray(self.numpy(self.tokens)),
                "scales": np.ascontiguousarray(self.numpy(self.scales)),
                "offsets": np.ascontiguousarray(self.offsets),
            },
            path,
        )

    def load(self, path):
        """
        Loads the arrays in full for subsequent upserts and deletes.

        Args:
            path: input file path
        """

        with safetensors.safe_open(path, framework="np") as source:
            self.tokens = self.tensor(source.get_tensor("tokens"))
            self.scales = self.tensor(source.get_tensor("scales"))
            self.offsets = source.get_tensor("offsets")
            self.buffers.clear()

    def close(self):
        """
        Releases encoder, arrays and the owning embeddings reference.
        """

        self.embeddings, self.encoder = None, None

        # Release published arrays and their allocated buffers
        self.tokens, self.scales, self.offsets = None, None, None
        self.buffers.clear()

    def tensor(self, array):
        """
        Converts CPU rows to the backend representation.

        Args:
            array: input array

        Returns:
            array in the backend representation
        """

        return array

    def numpy(self, array):
        """
        Converts stored rows to NumPy for persistence.

        Args:
            array: stored array

        Returns:
            NumPy array
        """

        return array
