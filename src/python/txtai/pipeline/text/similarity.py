"""
Similarity module
"""

from .crossencoder import CrossEncoder
from .labels import Labels
from .lateencoder import LateEncoder


class Similarity(Labels):
    """
    Computes similarity between query and list of text using a transformers model.
    """

    def __init__(self, path=None, quantize=False, gpu=True, model=None, dynamic=True, crossencode=False, lateencode=False, **kwargs):
        self.crossencoder, self.lateencoder = None, None

        if lateencode:
            # Load a late interaction encoder if lateencode set to True
            self.lateencoder = LateEncoder(path=path, gpu=gpu, **kwargs)
        else:
            # Use zero-shot classification if dynamic is True and crossencode is False, otherwise use standard text classification
            super().__init__(path, quantize, gpu, model, False if crossencode else dynamic, **kwargs)

            # Load as a cross-encoder if crossencode set to True
            self.crossencoder = CrossEncoder(model=self.pipeline) if crossencode else None

    # pylint: disable=W0222
    def __call__(self, query, texts, multilabel=True, labels=None, **kwargs):
        """
        Computes the similarity between query and list of text. Returns a list of
        (id, score) sorted by highest score, where id is the index in texts.

        This method supports query as a string or a list. If the input is a string,
        the return type is a 1D list of (id, score). If text is a list, a 2D list
        of (id, score) is returned with a row per string.

        Args:
            query: query text|list
            texts: list of text
            multilabel: labels are independent if True, scores are normalized to sum to 1 per text item if False, raw scores returned if None
            labels: optional list of labels to score by, only used with a cross-encoder model (crossencode=True) -
                    see CrossEncoder.__call__. Ignored otherwise.
            kwargs: additional keyword args

        Returns:
            list of (id, score)
        """

        if self.crossencoder:
            # pylint: disable=E1102
            return self.crossencoder(query, texts, multilabel, labels=labels)

        if self.lateencoder:
            return self.lateencoder(query, texts, **kwargs)

        # Build list of unique candidate labels, repeated queries share a label
        queries = [query] if isinstance(query, str) else query
        candidates = list(dict.fromkeys(queries))

        # Call Labels pipeline for texts using input queries as the candidate labels
        results = [dict(row) for row in super().__call__(texts, candidates, multilabel, **kwargs)]

        # Resolve the label id for each query - candidate index for dynamic labels, model label id for fixed labels
        ids = [candidates.index(q) if self.dynamic else next(iter(self.resolve([q])), None) for q in queries]

        # Build list of (id, score) per query sorted by highest score, queries that don't match a model label have no results
        scores = [sorted(((x, row[uid]) for x, row in enumerate(results) if uid in row), key=lambda x: x[1], reverse=True) for uid in ids]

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

        return self.lateencoder.encode(data, category) if self.lateencoder else data
