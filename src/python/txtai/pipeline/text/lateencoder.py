"""
Late encoder module
"""

from ...models import Models, PoolingFactory
from ..base import Pipeline

# Core library imports
from ...util import Library

library = Library()
np = library.numpy()
torch = library.torch()


class LateEncoder(Pipeline):
    """
    Computes similarity between query and list of text using a late interaction model.
    """

    # Limits token values and similarities per scoring batch, a batch has at least one query and one document
    scansize = 2**25

    def __init__(self, path=None, **kwargs):
        # Get device
        self.device = Models.device(Models.deviceid(kwargs.get("gpu", True)))

        # Disable fixed dimensional encoders to preserve raw multi-vectors
        encoders = {"muvera": None, "lemur": None}

        # Load model
        self.model = PoolingFactory.create(
            {
                "method": kwargs.get("method"),
                "path": path if path else "colbert-ir/colbertv2.0",
                "device": self.device,
                "tokenizer": kwargs.get("tokenizer"),
                "maxlength": kwargs.get("maxlength"),
                "modelargs": {**kwargs.get("vectors", {}), **encoders},
            }
        )

    def __call__(self, query, texts, limit=None):
        """
        Computes the similarity between query and list of text. Returns a list of
        (id, score) sorted by highest score, where id is the index in texts.

        This method supports query as a string or a list. If the input is a string,
        the return type is a 1D list of (id, score). If text is a list, a 2D list
        of (id, score) is returned with a row per string.

        Args:
            query: query text|list
            texts: list of text
            limit: maximum comparisons to return, defaults to all

        Returns:
            list of (id, score)
        """

        queries = [query] if isinstance(query, str) else query

        # Nonpositive limits and empty text have no matches
        if len(texts) == 0 or (limit is not None and limit <= 0):
            return [] if isinstance(query, str) else [[] for _ in queries]

        # Encode text to vectors
        queries = self.encode(queries, "query")
        data = self.encode(texts, "data") if isinstance(texts[0], str) else texts

        # Compute maximum similarity score
        scores = self.score(queries, data, limit) if len(queries) else []
        return scores[0] if isinstance(query, str) else scores

    def encode(self, data, category):
        """
        Encodes a batch of data using the underlying model.

        Args:
            data: input data
            category: encoding category

        Returns:
            encoded data
        """

        return torch.from_numpy(self.model.encode(data, category=category)).to(self.device)

    def score(self, queries, data, limit):
        """
        Computes the maximum similarity score between query vectors and data vectors.

        Args:
            queries: query vectors
            data: data vectors
            limit: query limit

        Returns:
            list of (id, score)
        """

        return self.rank(self.maxsim(queries, data), limit)

    def maxsim(self, queries, data):
        """
        Computes mean MaxSim for each query and document, in input order.

        Args:
            queries: padded query token vectors
            data: padded document token vectors

        Returns:
            NumPy score matrix with one row per query and one column per document
        """

        # Split queries when a single document fills a batch
        size = max(self.scansize // (data.shape[1] * queries.shape[1]), 1)
        if len(queries) > size:
            return np.concatenate([self.maxsim(batch, data) for batch in queries.split(size)])

        queries = self.flatten(queries)
        size = max(self.scansize // (data.shape[1] * max(queries[0].shape)), 1)
        return torch.cat([self.interact(queries, batch) for batch in data.split(size)], dim=1).cpu().numpy()

    def flatten(self, queries):
        """
        Joins the token vectors of all queries, dropping padded query tokens.

        Args:
            queries: padded query token vectors

        Returns:
            (token vectors, query index of each token vector, number of token vectors per query)
        """

        # Padding rows are all zeros, true token rows are unit normalized
        mask = queries.abs().sum(axis=-1) > 0
        owners, positions = mask.nonzero(as_tuple=True)
        return queries[owners, positions], owners, mask.sum(axis=1, keepdim=True).clamp(min=1)

    def interact(self, queries, data, offsets=None, scales=None):
        """
        Computes mean MaxSim for a batch of documents.

        Documents are either padded token vectors or, when offsets are set, contiguous token rows without padding.

        Args:
            queries: flattened queries
            data: document token vectors
            offsets: optional row boundaries, each document must have at least one row
            scales: optional scale of each row

        Returns:
            score tensor with one row per query and one column per document
        """

        tokens, owners, counts = queries

        # Similarity of each document token to each query token
        scores = data @ tokens.T
        if offsets is None:
            # Ignore padded data tokens
            scores = scores.masked_fill(~(data.abs().sum(axis=-1) > 0)[:, :, None], torch.finfo(scores.dtype).min)
        else:
            if scales is not None:
                scores = scores * scales[:, None]

            # Align rows by document, repeating the last row of shorter documents
            positions = torch.arange(int(offsets.diff().max()), device=scores.device)
            offsets = offsets.to(scores.device)
            scores = scores[torch.minimum(offsets[:-1, None] + positions, offsets[1:, None] - 1)]

        # Max score per document and query token, then mean score over the tokens of each query
        scores = scores.amax(axis=1)
        return scores.new_zeros((len(counts), len(scores))).index_add_(0, owners, scores.T) / counts

    def rank(self, scores, limit):
        """
        Selects the highest scoring documents for each query.

        Args:
            scores: query by document score matrix
            limit: maximum results per query, defaults to all when None

        Returns:
            list of (document position, score) per query
        """

        # Get top n matching indices and scores
        indices = np.argpartition(-scores, limit if limit and limit < scores.shape[1] else scores.shape[1] - 1)[:, :limit]
        scores = np.take_along_axis(scores, indices, axis=1)

        # argpartition doesn't order within the top n - sort each row by score descending
        order = np.argsort(-scores, axis=1)
        indices, scores = np.take_along_axis(indices, order, axis=1), np.take_along_axis(scores, order, axis=1)

        results = []
        for x, index in enumerate(indices):
            results.append(list(zip(index.tolist(), scores[x].tolist())))

        return results
