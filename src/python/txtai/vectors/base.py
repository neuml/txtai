"""
Vectors module
"""

import contextlib
import json
import os
import tempfile
import uuid
import zlib

from ..pipeline import Tokenizer

from .recovery import Recovery

# Core library imports
from ..util import Library

np = Library().numpy()


class Vectors:
    """
    Base class for vector models. Vector models transform input content into numeric vectors.
    """

    def __init__(self, config, scoring, models):
        """
        Creates a new vectors instance.

        Args:
            config: vector configuration
            scoring: optional scoring instance for term weighting
            models: models cache
        """

        # Store parameters
        self.config = config
        self.scoring = scoring
        self.models = models

        if config:
            # Detect if this is an initialized configuration
            self.initialized = "dimensions" in config

            # Enables optional string tokenization
            self.tokenize = config.get("tokenize")

            # Load model
            self.model = self.load(config.get("path"))

            # Encode batch size - controls underlying model batch size when encoding vectors
            self.encodebatch = config.get("encodebatch", 32)

            # Embeddings instructions
            self.instructions = config.get("instructions")

            # Truncate embeddings to this dimensionality
            self.dimensionality = config.get("dimensionality")

            # Scalar quantization - supports 1-bit through 8-bit quantization
            quantize = config.get("quantize")
            self.qbits = max(min(quantize, 8), 1) if isinstance(quantize, int) and not isinstance(quantize, bool) else None

    def loadmodel(self, path):
        """
        Loads vector model at path.

        Args:
            path: path to vector model

        Returns:
            vector model
        """

        raise NotImplementedError

    def encode(self, data, category=None):
        """
        Encodes a batch of data using vector model.

        Args:
            data: batch of data
            category: optional category for instruction-based embeddings

        Return:
            transformed data
        """

        raise NotImplementedError

    def load(self, path):
        """
        Loads a model using the current configuration. This method will return previously cached models
        if available.

        Returns:
            model
        """

        # Build a cache key from settings that change the loaded model when a configuration is present.
        if self.config:
            config = {"path": path, "method": self.config.get("method"), "vectors": self.config.get("vectors", {})}
            key = json.dumps(config, sort_keys=True, default=str)
        else:
            key = path

        # Check if model is cached
        if self.models and key in self.models:
            return self.models[key]

        # Create new model
        model = self.loadmodel(path)

        # Store model in cache
        if self.models is not None and path:
            self.models[key] = model

        return model

    def index(self, documents, batchsize=500, checkpoint=None):
        """
        Converts a list of documents to a temporary file with embeddings arrays. Returns a tuple of document ids,
        number of dimensions and temporary file with embeddings.

        Args:
            documents: list of (id, data, tags)
            batchsize: index batch size
            checkpoint: optional checkpoint directory, enables indexing restart

        Returns:
            (ids, dimensions, batches, stream)
        """

        ids, dimensions, batches, stream = [], None, 0, None

        # Generate recovery config if checkpoint is set
        vectorsid = self.vectorsid() if checkpoint else None
        recovery = Recovery(checkpoint, vectorsid, self.loadembeddings) if checkpoint else None

        # Convert all documents to embedding arrays, stream embeddings to disk to control memory usage
        try:
            with self.spool(checkpoint, vectorsid) as output, self.checksumspool(checkpoint, vectorsid) as checksums:
                stream = output.name
                batch = []
                for document in documents:
                    batch.append(document)

                    if len(batch) == batchsize:
                        # Convert batch to embeddings
                        uids, dimensions = self.batch(batch, output, checksums, recovery)
                        ids.extend(uids)
                        batches += 1

                        batch = []

                # Final batch
                if batch:
                    uids, dimensions = self.batch(batch, output, checksums, recovery)
                    ids.extend(uids)
                    batches += 1

        except Exception:
            # Remove temporary file (if checkpointing is disabled), checkpoint files are kept to restart indexing
            if stream and not checkpoint:
                os.remove(stream)

            raise

        return (ids, dimensions, batches, stream)

    def vectors(self, documents, batchsize=500, checkpoint=None, buffer=None, dtype=None):
        """
        Bulk encodes documents into vectors using index(). Return the data as a mmap-ed array.

        Args:
            documents: list of (id, data, tags)
            batchsize: index batch size
            checkpoint: optional checkpoint directory, enables indexing restart
            buffer: file path used for memmap buffer
            dtype: dtype for buffer

        Returns:
            (ids, dimensions, embeddings)
        """

        # Consume stream and transform documents to vectors
        ids, dimensions, batches, stream = self.index(documents, batchsize, checkpoint)

        # Check that embeddings are available and load as a memmap
        embeddings = None
        if ids:
            # Write batches
            embeddings = np.memmap(buffer, dtype=dtype, shape=(len(ids), dimensions), mode="w+")
            with open(stream, "rb") as queue:
                x = 0
                for _ in range(batches):
                    batch = self.loadembeddings(queue)
                    embeddings[x : x + batch.shape[0]] = batch
                    x += batch.shape[0]

        # Remove temporary file (if checkpointing is disabled)
        if not checkpoint:
            os.remove(stream)

        return (ids, dimensions, embeddings)

    def close(self):
        """
        Closes this vectors instance.
        """

        self.model = None

    def transform(self, document):
        """
        Transforms document into an embeddings vector.

        Args:
            document: (id, data, tags)

        Returns:
            embeddings vector
        """

        # Prepare input document for vectors model and build embeddings
        return self.batchtransform([document])[0]

    def batchtransform(self, documents, category=None):
        """
        Transforms batch of documents into embeddings vectors.

        Args:
            documents: list of documents used to build embeddings
            category: category for instruction-based embeddings

        Returns:
            embeddings vectors
        """

        # Prepare input documents for vectors model
        documents = [self.prepare(data, category) for _, data, _ in documents]

        # Skip encoding data if it's already an array
        if documents and isinstance(documents[0], np.ndarray):
            embeddings = np.array(documents, dtype=np.float32)

            # Single vectors per document get the same truncation, normalization and quantization as
            # encoded data, so precomputed vectors are scored the same way. Other shapes are returned as-is.
            return self.postprocess(embeddings) if embeddings.ndim == 2 else embeddings

        return self.vectorize(documents, category)

    def dot(self, queries, data):
        """
        Calculates the dot product similarity between queries and documents. This method
        assumes each of the inputs are normalized. Quantized vectors are scored as
        1.0 - (hamming distance / total number of bits), the same as ANN search.

        Args:
            queries: queries
            data: search data

        Returns:
            dot product scores
        """

        # Quantized vectors are packed bits. Mapping each bit to +/-1 makes the dot product a linear function of the hamming distance.
        if queries.dtype == np.uint8:
            queries, data = [np.unpackbits(x, axis=1).astype(np.float32) * 2 - 1 for x in (queries, data)]
            return (0.5 + np.dot(queries, data.T).astype(np.float64) / (2 * queries.shape[1])).tolist()

        return np.dot(queries, data.T).tolist()

    def vectorsid(self):
        """
        Generates vectors uid for this vectors instance.

        Returns:
            vectors uid
        """

        # Select config options that determine uniqueness
        select = ["path", "method", "tokenizer", "maxlength", "tokenize", "instructions", "dimensionality", "quantize"]
        config = {k: v for k, v in self.config.items() if k in select}
        config.update(self.config.get("vectors", {}))

        # Generate a deterministic UUID
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, json.dumps(config, sort_keys=True)))

    def spool(self, checkpoint, vectorsid):
        """
        Opens a spool file for queuing generated vectors.

        Args:
            checkpoint: optional checkpoint directory, enables indexing restart
            vectorsid: vectors uid for current configuration

        Returns:
            vectors spool file
        """

        # Spool to vectors checkpoint file
        if checkpoint:
            os.makedirs(checkpoint, exist_ok=True)
            return open(f"{checkpoint}/{vectorsid}", "wb")

        # Spool to temporary file
        return tempfile.NamedTemporaryFile(mode="wb", suffix=".npy", delete=False)

    def checksumspool(self, checkpoint, vectorsid):
        """
        Opens a companion file to store each batch's checksum alongside a checkpoint, used by a
        future recovery attempt to confirm a checkpointed batch still matches. Kept separate from
        the embeddings checkpoint file so that file's format is unchanged - a checkpoint from
        before this file existed is still read normally, just without checksum verification.

        Args:
            checkpoint: optional checkpoint directory, enables indexing restart
            vectorsid: vectors uid for current configuration

        Returns:
            checksum spool file, or a no-op context when checkpointing is disabled
        """

        if checkpoint:
            return open(f"{checkpoint}/{vectorsid}.checksums", "w", encoding="utf-8")

        return contextlib.nullcontext()

    def checksum(self, ids, data):
        """
        Computes a stable checksum for a batch's ids and raw document content, as a single
        value. Used to confirm a recovered checkpoint batch still matches the batch currently being
        built at that position - matching ids alone isn't enough, since the same id can carry
        different content across runs (an updated row from the source, for example).

        Args:
            ids: ids for this batch
            data: raw document content for this batch, prior to any model-specific preparation

        Returns:
            checksum identifying this batch's ids and content. Not a security use case, just a
            change-detection check against the current batch, so a fast CRC32 is used in place of
            a cryptographic hash.
        """

        # NumPy's string representation omits the middle of long vectors and rounds small differences.
        # Read numeric arrays in logical row order, including non-contiguous views.
        data = [
            (
                {"dtype": x.dtype.str, "shape": x.shape, "crc32": zlib.crc32(np.ascontiguousarray(x))}
                if isinstance(x, np.ndarray) and x.dtype.kind in "buifc"
                else x
            )
            for x in data
        ]
        try:
            encoded = json.dumps([ids, data], sort_keys=True, default=str).encode("utf-8")
        except TypeError:
            encoded = str((ids, data)).encode("utf-8")

        return format(zlib.crc32(encoded), "08x")

    def batch(self, documents, output, checksums, recovery):
        """
        Builds a batch of embeddings.

        Args:
            documents: list of documents used to build embeddings
            output: output temp file to store embeddings
            checksums: output file to store this batch's checksum, only used when recovery is enabled
            recovery: optional recovery instance

        Returns:
            (ids, dimensions) list of ids and number of dimensions in embeddings
        """

        ids = [uid for uid, _, _ in documents]
        dimensions = None

        # Only compute a checksum when recovery is enabled (checkpoint is set) - it's only ever read
        # back in that case, so there's no reason to pay for it otherwise
        checksum = self.checksum(ids, [data for _, data, _ in documents]) if recovery is not None else None

        # Prepare input documents for vectors model
        prepared = [self.prepare(data, "data") for _, data, _ in documents]

        # Attempt to read embeddings from a recovery file, only trusting a batch whose recorded
        # checksum matches this one
        embeddings = recovery(checksum) if recovery else None
        embeddings = self.vectorize(prepared, "data") if embeddings is None else embeddings
        if embeddings is not None:
            dimensions = embeddings.shape[1]
            self.saveembeddings(output, embeddings)

            # Only record the checksum once its embeddings are fully written, so a checksum is
            # never found without a matching batch on a later recovery attempt
            if checksum is not None:
                checksums.write(checksum + "\n")

        return (ids, dimensions)

    def prepare(self, data, category=None):
        """
        Prepares input data for vector model.

        Args:
            data: input data
            category: category for instruction-based embeddings

        Returns:
            data formatted for vector model
        """

        # Prepares tokens for the model
        data = self.tokens(data)

        # Default instruction category
        category = category if category else "query"

        # Prepend instructions, if applicable
        if self.instructions and category in self.instructions and isinstance(data, str):
            # Prepend category instruction
            data = f"{self.instructions[category]}{data}"

        return data

    def tokens(self, data):
        """
        Prepare data as tokens model can accept.

        Args:
            data: input data

        Returns:
            tokens formatted for model
        """

        # Optional string tokenization
        if self.tokenize and isinstance(data, str):
            data = Tokenizer.tokenize(data)

        # Convert token list to string
        if isinstance(data, list):
            data = " ".join(data)

        return data

    def vectorize(self, data, category=None):
        """
        Runs data vectorization, which consists of the following steps.

          1. Encode data into vectors using underlying model
          2. Truncate vectors, if necessary
          3. Normalize vectors
          4. Quantize vectors, if necessary

        Args:
            data: input data
            category: category for instruction-based embeddings

        Returns:
            embeddings vectors
        """

        # Default instruction category
        category = category if category else "query"

        # Transform data into vectors
        embeddings = self.encode(data, category)

        return self.postprocess(embeddings) if embeddings is not None else embeddings

    def postprocess(self, embeddings):
        """
        Applies the steps that run after encoding: truncation, normalization and quantization.

        Args:
            embeddings: 2 dimensional embeddings array

        Returns:
            embeddings vectors
        """

        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2 dimensional vectors, produced {embeddings.ndim} dimensions")

        # Truncate embeddings, if necessary
        if self.dimensionality and self.dimensionality < embeddings.shape[1]:
            embeddings = self.truncate(embeddings)

        # Normalize data
        embeddings = self.normalize(embeddings)

        # Apply quantization, if necessary
        if self.qbits:
            embeddings = self.quantize(embeddings)

        return embeddings

    def loadembeddings(self, f):
        """
        Loads embeddings from file.

        Args:
            f: file to load from

        Returns:
            embeddings
        """

        return np.load(f, allow_pickle=False)

    def saveembeddings(self, f, embeddings):
        """
        Saves embeddings to output.

        Args:
            f: output file
            embeddings: embeddings to save
        """

        np.save(f, embeddings, allow_pickle=False)

    def truncate(self, embeddings):
        """
        Truncates embeddings to the configured dimensionality.

        This is only useful for models trained to store more important information in
        earlier dimensions such as Matryoshka Representation Learning (MRL).

        Args:
            embeddings: input embeddings

        Returns:
            truncated embeddings
        """

        return embeddings[:, : self.dimensionality]

    def normalize(self, embeddings):
        """
        Normalizes embeddings using L2 normalization. Operation applied directly on array.

        Args:
            embeddings: input embeddings

        Returns:
            embeddings
        """

        # Calculation is different for matrices vs vectors. Zero vectors
        # (e.g. precomputed/external vectors for empty input) are kept as
        # zero vectors rather than dividing by a zero norm, which would
        # turn the whole row into NaNs. Same approach as Reducer.
        if len(embeddings.shape) > 1:
            norms = np.linalg.norm(embeddings, axis=1)[:, np.newaxis]
            norms[norms == 0] = 1
            embeddings /= norms
        else:
            norm = np.linalg.norm(embeddings)
            if norm:
                embeddings /= norm

        return embeddings

    def quantize(self, embeddings):
        """
        Quantizes embeddings using scalar quantization.

        Args:
            embeddings: input embeddings

        Returns:
            quantized embeddings
        """

        # Scale factor is midpoint in range
        factor = 2 ** (self.qbits - 1)

        # Quantize to uint8
        scalars = embeddings * factor
        scalars = scalars.clip(-factor, factor - 1) + factor
        scalars = scalars.astype(np.uint8)

        # Transform uint8 to bits
        bits = np.unpackbits(scalars.reshape(-1, 1), axis=1)

        # Remove unused bits (i.e. for 3-bit quantization, the leading 5 bits are removed)
        bits = bits[:, -self.qbits :]

        # Reshape using original data dimensions and pack bits into uint8 array
        return np.packbits(bits.reshape(embeddings.shape[0], embeddings.shape[1] * self.qbits), axis=1)
