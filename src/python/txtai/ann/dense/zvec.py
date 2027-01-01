"""
zvec module
"""

import math
import os
import shutil
import tempfile

# Conditional import
try:
    import zvec

    ZVEC = True
except ImportError:
    ZVEC = False

from ...archive import ArchiveFactory
from ..base import ANN


class Zvec(ANN):
    """
    Builds an ANN index using the zvec library.
    """

    def __init__(self, config):
        super().__init__(config)

        if not ZVEC:
            raise ImportError('zvec is not available - install "ann" extra to enable')

        self.directory = None
        self.path = None

    def load(self, path):
        self.close()
        self.directory = tempfile.mkdtemp()
        self.path = os.path.join(self.directory, "index")

        try:
            archive = ArchiveFactory.create(self.directory)
            archive.load(path, "tar")
            self.backend = zvec.open(self.path)
        except Exception:
            self.close()
            raise

    def index(self, embeddings):
        self.close()

        # Lookup index settings
        param, metadata = self.indexparam(embeddings.shape[0])

        # Create collection
        self.directory = tempfile.mkdtemp()
        self.path = os.path.join(self.directory, "index")
        schema = zvec.CollectionSchema(
            name="txtai",
            vectors=zvec.VectorSchema("embedding", self.datatype(), self.config["dimensions"], index_param=param),
        )
        self.backend = zvec.create_and_open(path=self.path, schema=schema)

        # Add items - position in embeddings is used as the id
        self.insert(embeddings, 0)

        # Build index
        self.backend.optimize()

        # Add id offset and index build metadata
        self.config["offset"] = embeddings.shape[0]
        self.metadata({**metadata, "zvec": zvec.__version__})

    def append(self, embeddings):
        self.insert(embeddings, self.config["offset"])

        # Add new items to index
        self.backend.optimize()

        # Update id offset and index metadata
        self.config["offset"] += embeddings.shape[0]
        self.metadata()

    def delete(self, ids):
        # Check length, ids can be a NumPy array
        if len(ids):
            self.backend.delete([str(uid) for uid in ids])

    def search(self, queries, limit):
        # Nonpositive limits have no matches
        if limit <= 0:
            return [[] for _ in queries]

        # Lookup search settings
        param = self.queryparam()

        results = []
        for query in queries:
            matches = self.backend.query(
                zvec.Query(field_name="embedding", vector=self.prepare(query), param=param),
                topk=limit,
            )
            results.append([(int(match.id), float(match.score)) for match in matches])

        return results

    def count(self):
        return self.backend.stats.doc_count

    def save(self, path):
        self.backend.flush()
        self.backend = None

        archive = ArchiveFactory.create(self.directory)
        archive.save(path, "tar")
        self.backend = zvec.open(self.path)

    def close(self):
        # Parent logic releases the collection and its file locks
        super().close()

        if self.directory and os.path.exists(self.directory):
            shutil.rmtree(self.directory)

        self.directory = None
        self.path = None

    def insert(self, embeddings, offset):
        """
        Inserts embeddings starting at offset.

        Args:
            embeddings: embeddings array
            offset: starting id
        """

        if embeddings.shape[0]:
            for start in range(0, embeddings.shape[0], 1024):
                batch = embeddings[start : start + 1024]
                self.backend.insert(
                    [zvec.Doc(id=str(offset + start + uid), vectors={"embedding": self.prepare(embedding)}) for uid, embedding in enumerate(batch)]
                )

    def indexparam(self, count):
        """
        Gets the index parameters for the ``index`` setting: ``hnsw`` (default), ``hnswrabitq``, ``flat``, ``ivf``,
        ``ivfrabitq`` or ``diskann``.

        Args:
            count: number of embeddings rows

        Returns:
            (zvec index parameters, index build metadata)
        """

        index, metric = self.setting("index", "hnsw"), zvec.MetricType.IP

        if index == "flat":
            return zvec.FlatIndexParam(metric_type=metric), {"index": index}

        if index == "ivf":
            nlist = self.setting("nlist", self.cells(count))
            return zvec.IVFIndexParam(metric_type=metric, n_list=nlist), {"index": index, "nlist": nlist}

        if index == "ivfrabitq":
            nlist, nbits = self.setting("nlist", self.cells(count)), self.setting("nbits", 7)
            param = zvec.IvfRabitqIndexParam(metric_type=metric, nlist=nlist, total_bits=nbits)
            return param, {"index": index, "nlist": nlist, "nbits": nbits}

        if index == "diskann":
            maxdegree, listsize = self.setting("maxdegree", 100), self.setting("listsize", 50)
            param = zvec.DiskAnnIndexParam(metric_type=metric, max_degree=maxdegree, list_size=listsize)
            return param, {"index": index, "maxdegree": maxdegree, "listsize": listsize}

        if index == "hnswrabitq":
            efconstruction, m, nbits = self.setting("efconstruction", 200), self.setting("m", 50), self.setting("nbits", 7)
            param = zvec.HnswRabitqIndexParam(metric_type=metric, total_bits=nbits, m=m, ef_construction=efconstruction)
            return param, {"index": index, "efconstruction": efconstruction, "m": m, "nbits": nbits}

        if index == "hnsw":
            efconstruction, m = self.setting("efconstruction", 200), self.setting("m", 50)
            param = zvec.HnswIndexParam(metric_type=metric, m=m, ef_construction=efconstruction)
            return param, {"index": index, "efconstruction": efconstruction, "m": m}

        raise ValueError(f"Unsupported zvec index: {index} - options are hnsw, hnswrabitq, flat, ivf, ivfrabitq, diskann")

    def queryparam(self):
        """
        Gets the query parameters for the ``index`` setting.

        Returns:
            zvec query parameters
        """

        index = self.setting("index", "hnsw")

        if index == "flat":
            return None

        if index == "ivf":
            return zvec.IVFQueryParam(nprobe=self.setting("nprobe", 10))

        # RaBitQ scores are estimates that aren't inner products, refine them with the stored vectors by default
        if index == "ivfrabitq":
            return zvec.IvfRabitqQueryParam(nprobe=self.setting("nprobe", 10), is_using_refiner=self.setting("refine", True))

        if index == "diskann":
            return zvec.DiskAnnQueryParam(list_size=self.setting("searchlistsize", 300))

        if index == "hnswrabitq":
            return zvec.HnswRabitqQueryParam(ef=self.setting("efsearch", 300), is_using_refiner=self.setting("refine", True))

        return zvec.HnswQueryParam(ef=self.setting("efsearch", 300))

    def cells(self, count):
        """
        Calculates the number of IVF cells for an IVF index, same as the Faiss backend.

        Args:
            count: number of embeddings rows

        Returns:
            number of IVF cells
        """

        # Calculate number of IVF cells where x = min(4 * sqrt(embeddings count), embeddings count / 39)
        return max(min(round(4 * math.sqrt(count)), int(count / 39)), 1)

    def datatype(self):
        """
        Gets the vector data type.

        The ``datatype`` setting selects it: ``fp32`` (default), ``fp16`` or ``int8``.
        ``int8`` stores integer vectors, so the embeddings handed to this backend must
        already be integers. ``fp64`` is not offered because zvec 0.8.0 rejects
        ``VECTOR_FP64`` for dense vector fields.

        Returns:
            zvec vector data type
        """

        types = self.datatypes()
        datatype = self.setting("datatype", "fp32")
        if datatype not in types:
            raise ValueError(f"Unsupported zvec datatype: {datatype} - options are {', '.join(types)}")

        return types[datatype]

    def datatypes(self):
        """
        Gets the supported vector data types.

        Returns:
            dict of datatype setting to zvec vector data type
        """

        return {
            "fp32": zvec.DataType.VECTOR_FP32,
            "fp16": zvec.DataType.VECTOR_FP16,
            "int8": zvec.DataType.VECTOR_INT8,
        }

    def prepare(self, data):
        """
        Prepares data for the vector field.

        Args:
            data: input data

        Returns:
            data formatted for zvec
        """

        return data.tolist()
