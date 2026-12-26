"""
Sparse module
"""

from contextlib import suppress
from queue import Queue
from threading import Thread

from ..ann import SparseANNFactory
from ..vectors import SparseVectorsFactory

from .base import Scoring
from .normalize import Normalize


class Sparse(Scoring):
    """
    Sparse vector scoring.
    """

    # End of stream message
    COMPLETE = 1

    def __init__(self, config=None, models=None):
        super().__init__(config)

        # Vector configuration
        mapping = {"vectormethod": "method", "vectornormalize": "normalize"}
        config = {k: v for k, v in config.items() if k not in mapping.values()}
        for k, v in mapping.items():
            if k in config:
                config[v] = config[k]

        # Load the SparseVectors model
        self.model = SparseVectorsFactory.create(config, models)

        # Normalize search outputs if vectors are not normalized already
        # Supports: True (default linear, scale=30.0), float (custom scale),
        #           "bb25"/"bayes" (Bayesian sigmoid calibration), False (disabled)
        self.isnormalize = self.config.get("normalize", True)

        # Create Bayesian normalizer when a Bayesian method is configured
        self.normalizer = None
        if isinstance(self.isnormalize, (str, dict)):
            normalizer = Normalize(self.isnormalize)
            if normalizer.isbayes():
                self.normalizer = normalizer

        # Sparse ANN
        self.ann = None

        # Encoding processing parameters
        self.batch = self.config.get("batch", 1024)
        self.thread, self.queue, self.data = None, None, None

        # Error raised by the encoding thread, re-raised by stop()
        self.error = None

        # True once stream() has consumed the COMPLETE message
        self.streamcomplete = False

    def insert(self, documents, index=None, checkpoint=None):
        # Start processing thread, if necessary
        self.start(checkpoint)

        data = []
        for uid, document, tags in documents:
            # Extract text, if necessary
            if isinstance(document, dict):
                document = document[self.text] if document.get(self.text) is not None else document.get(self.object)

            if document is not None:
                # Add data
                data.append((uid, " ".join(document) if isinstance(document, list) else document, tags))

        # Add batch of data
        self.queue.put(data)

    def delete(self, ids):
        self.ann.delete(ids)

    def rollback(self, ids):
        # Discard pending data, it's only added to the ANN by index and upsert
        with suppress(Exception):
            self.stop()

    def index(self, documents=None):
        # Insert documents, if provided
        if documents:
            self.insert(documents)

        # Create ANN, if there is pending data
        embeddings = self.stop()
        if embeddings is not None:
            self.ann = SparseANNFactory.create(self.config)
            self.ann.index(embeddings)

    def upsert(self, documents=None):
        # Insert documents, if provided
        if documents:
            self.insert(documents)

        # Check for existing index and pending data
        if self.ann:
            embeddings = self.stop()
            if embeddings is not None:
                self.ann.append(embeddings)
        else:
            self.index()

    def weights(self, tokens):
        # Not supported
        return None

    def search(self, query, limit=3):
        return self.batchsearch([query], limit)[0]

    def batchsearch(self, queries, limit=3, threads=True):
        # No results when index is empty
        if not self.ann:
            return [[] for _ in queries]

        # Convert queries to embedding vectors
        embeddings = self.model.batchtransform((None, query, None) for query in queries)

        # Run ANN search
        scores = self.ann.search(embeddings, limit)

        # Normalize scores if normalization IS enabled AND vector normalization IS NOT enabled
        return self.normalize(embeddings, scores) if self.isnormalize and not self.model.isnormalize else scores

    def count(self):
        return self.ann.count() if self.ann else 0

    def load(self, path):
        self.ann = SparseANNFactory.create(self.config)
        self.ann.load(path)

    def save(self, path):
        # Save Sparse ANN
        if self.ann:
            self.ann.save(path)

    def close(self):
        # Close Sparse ANN
        if self.ann:
            self.ann.close()

        # Clear parameters
        self.model, self.ann, self.thread, self.queue = None, None, None, None

    def issparse(self):
        return True

    def isnormalized(self):
        return self.isnormalize or self.model.isnormalize

    def isbayes(self):
        return self.normalizer is not None

    def start(self, checkpoint):
        """
        Starts an encoding processing thread.

        Args:
            checkpoint: checkpoint directory
        """

        if not self.thread:
            self.queue = Queue(5)
            self.error, self.streamcomplete = None, False
            self.thread = Thread(target=self.encode, args=(checkpoint,))
            self.thread.start()

    def stop(self):
        """
        Stops an encoding processing thread. Returns processed results.

        Raises:
            Exception: re-raises any exception raised by the encoding thread

        Returns:
            results
        """

        results = None
        if self.thread:
            # Send EOS message
            self.queue.put(Sparse.COMPLETE)

            self.thread.join()
            self.thread, self.queue = None, None

            # Re-raise encoding thread errors, so sparse index/upsert failures
            # surface the same as the dense path
            if self.error:
                error, self.error = self.error, None
                raise error

            # Get return value
            results = self.data
            self.data = None

        return results

    def encode(self, checkpoint):
        """
        Encodes streaming data.

        Args:
            checkpoint: checkpoint directory
        """

        try:
            # Streaming encoding of data
            _, dimensions, self.data = self.model.vectors(self.stream(), self.batch, checkpoint)

            # Save number of dimensions
            self.config["dimensions"] = dimensions
        except Exception as ex:  # pylint: disable=broad-exception-caught
            # Keep the exception to re-raise on stop(). All model errors must be
            # captured here, so they surface instead of failing silently.
            self.error = ex

            # Drain the queue so a producer blocked on a full queue can't hang.
            # Skip draining if stream() already consumed the COMPLETE message,
            # as there is nothing left to read.
            if not self.streamcomplete:
                for _ in self.stream():
                    pass

    def stream(self):
        """
        Streams data from an input queue until end of stream message received.
        """

        batch = self.queue.get()
        while batch != Sparse.COMPLETE:
            yield from batch
            batch = self.queue.get()

        # Flag that the end of stream message was consumed
        self.streamcomplete = True

    def normalize(self, queries, scores):
        """
        Normalize query results.

        When Bayesian normalization is configured, applies sigmoid calibration
        with per-query adaptive parameters (beta=median, alpha=1/std) to produce
        calibrated probabilities in [0, 1]. Otherwise, applies linear normalization
        using the max query score.

        Args:
            queries: query vectors
            scores: query results

        Returns:
            normalized query results
        """

        # Bayesian sigmoid calibration
        if self.normalizer:
            return [self.normalizer.bayes(result) if result else [] for result in scores]

        # Default linear normalization. A numeric normalize setting is a custom scale factor.
        scale = 30.0 if isinstance(self.isnormalize, (bool, str, dict)) else self.isnormalize

        # Only the diagonal is needed. Bound the pairwise output of the vector model,
        # including for custom models that implement their own dot product.
        results, batchsize = [], 32
        for start in range(0, len(scores), batchsize):
            batch = queries[start : start + batchsize]
            maxscores = self.model.dot(batch, batch)
            for x, result in enumerate(scores[start : start + batchsize]):
                maxscore = max(maxscores[x][x] / scale, scale)
                maxscore = max(maxscore, result[0][1]) if result else maxscore

                results.append([(uid, score / maxscore) for uid, score in result])

        return results
