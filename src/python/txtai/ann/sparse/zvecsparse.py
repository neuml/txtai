"""
ZvecSparse module
"""

# Conditional import
try:
    import zvec
except ImportError:
    pass

from ..dense import Zvec


class ZvecSparse(Zvec):
    """
    Builds a Sparse ANN index using the zvec library.
    """

    def search(self, queries, limit):
        # Nonpositive limits have no matches
        if limit <= 0:
            return [[] for _ in queries]

        # Lookup search settings
        param = self.queryparam()

        results = []
        for query in queries:
            # zvec requires at least one non-zero value per query
            matches = self.backend.query(zvec.Query(field_name="embedding", vector=self.prepare(query), param=param), topk=limit) if query.nnz else []
            results.append([(int(match.id), float(match.score)) for match in matches])

        return results

    def datatypes(self):
        return {
            "fp32": zvec.DataType.SPARSE_VECTOR_FP32,
            "fp16": zvec.DataType.SPARSE_VECTOR_FP16,
        }

    def prepare(self, data):
        return {int(index): float(value) for index, value in zip(data.indices, data.data)}
