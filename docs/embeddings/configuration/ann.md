# ANN

Approximate Nearest Neighbor (ANN) index configuration for storing vector embeddings.

## backend
```yaml
backend: faiss|hnsw|annoy|ggml|milvus|numpy|rabitq|torch|turbovec|zvec|pgvector|sqlite|custom
```

Sets the ANN backend. Defaults to `faiss`. Additional backends are available via the [ann](../../../install/#ann) extras package. Set custom backends via setting this parameter to the fully resolvable class string.

Backend-specific settings are set with a corresponding configuration object having the same name as the backend (i.e. annoy, faiss, or hnsw). These are optional and set to defaults if omitted.

### faiss
```yaml
faiss:
    components: comma separated list of components - defaults to "IDMap,Flat" for small
                indices and "IVFx,Flat" for larger indexes where
                x = min(4 * sqrt(embeddings count), embeddings count / 39)
                automatically calculates number of IVF cells when omitted (supports "IVF,Flat")
    nprobe: search probe setting (int) - defaults to x/16 (as defined above)
            for larger indexes
    nflip: same as nprobe - only used with binary hash indexes
    quantize: store vectors with x-bit precision vs 32-bit (boolean|int)
              true sets 8-bit precision, false disables, int sets specified
              precision
    mmap: load as on-disk index (boolean) - trade query response time for a
          smaller RAM footprint, defaults to false. memory-mapped IVF indexes
          are read-only, upserts and deletes require loading without mmap
    sample: percent of data to use for model training (0.0 - 1.0)
            reduces indexing time for larger (>1M+ row) indexes, defaults to 1.0
```

Faiss supports both floating point and binary indexes. Floating point indexes are the default. Binary indexes are used when indexing scalar-quantized datasets.

See the following Faiss documentation links for more information.

- [Guidelines for choosing an index](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index)
- [Index configuration summary](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)
- [Index Factory](https://github.com/facebookresearch/faiss/wiki/The-index-factory)
- [Binary Indexes](https://github.com/facebookresearch/faiss/wiki/Binary-indexes)
- [Search Tuning](https://github.com/facebookresearch/faiss/wiki/Faster-search)

Note: For macOS users, an existing bug in an upstream package restricts the number of processing threads to 1. This limitation is managed internally to prevent system crashes.

### hnsw
```yaml
hnsw:
    efconstruction:  ef_construction param for init_index (int) - defaults to 200
    m: M param for init_index (int) - defaults to 16
    randomseed: random-seed param for init_index (int) - defaults to 100
    efsearch: ef search param (int) - defaults to None and not set
```

See [Hnswlib documentation](https://github.com/nmslib/hnswlib/blob/master/ALGO_PARAMS.md) for more information on these parameters.

### annoy
```yaml
annoy:
    ntrees: number of trees (int) - defaults to 10
    searchk: search_k search setting (int) - defaults to -1
```

See [Annoy documentation](https://github.com/spotify/annoy#full-python-api) for more information on these parameters. Note that annoy indexes can not be modified after creation, upserts/deletes and other modifications are not supported.

### ggml
```yaml
ggml:
    gpu: enable GPU - defaults to True
    quantize: sets the tensor quantization - defaults to F32
    querysize: query buffer size - defaults to 64
```

The [GGML](https://github.com/ggml-org/ggml) backend is a k-nearest neighbors backend. It stores tensors using GGML and [GGUF](https://huggingface.co/docs/hub/en/gguf). It supports GPU-enabled operations and supports quantization. GGML is the framework used by [llama.cpp](https://github.com/ggml-org/llama.cpp).

[See this](https://github.com/ggml-org/ggml/blob/master/include/ggml.h#L379) for a list of quantization types.

### milvus

```yaml
milvus:
    m: number of HNSW links per element (int) - defaults to 50
```

### numpy

```yaml
numpy:
    safetensors: stores vectors using the safetensors format
                 defaults to NumPy array storage
```

The NumPy backend is a k-nearest neighbors backend. It's designed for simplicity and works well with smaller datasets that fit into memory.

### rabitq

```yaml
rabitq:
    mode: index mode (ivf or hnsw) - defaults to "ivf"
    nbits: number of quantization bits per dimension (int) - defaults to 1,
           supports 1 to 9 in both modes, ivf mode also supports 32 which
           keeps raw vectors for reranking
    clusters: number of IVF clusters (int) - defaults to
              max(1, min(round(4 * sqrt(embeddings count)), embeddings count))
    nprobe: search probe setting for ivf mode (int) - defaults to
            max(1, round(num_clusters/16))
    m: M param for hnsw mode (int) - defaults to 16
    efconstruction: ef_construction param for hnsw mode (int) - defaults to 200
    efsearch: ef search param for hnsw mode (int) - defaults to None and not set
    randomseed: random-seed param for hnsw mode (int) - defaults to 100
```

The [rabitq](https://github.com/VectorDB-NTU/RaBitQ-Library) backend is a quantized index powered by the [RaBitQ algorithm](https://doi.org/10.1145/3725413). It supports ivf and hnsw search modes. Vectors are stored with 1-bit quantization by default. More bits increase accuracy at the cost of memory. The index is stored as a single file and no vectors are kept outside of it. With nbits set to 32, the vectors are stored in the index for reranking. Both modes support upserts and deletes. Deleted rows keep their storage. Rows added after the first index are assigned to the clusters trained when the index was built, so recall can drop if the new data differs from the original data. Rebuild the index to train new clusters.

In hnsw mode, deleted rows also take slots in the search candidate list, so `efsearch` (the larger of 64 and the limit when not set) is scaled by the ratio of stored rows to live rows at search time. Search time grows with that ratio until the index is rebuilt. Repeatedly upserting rows with unchanged vectors can leave searches returning fewer results than the limit, down to 0, including searches for other rows, and a higher `efsearch` often does not help: in tests with random vectors on rabitqlib 0.8.5 and 0.11.0 this was rare after a single upsert and common after about 2 * `m` upserts of the same row (32 with the default `m`), while on 0.11.1 it was rarer after a single upsert and seen from about 100 upserts of the same row or about 220 rounds of upserting a whole index. Upgrading rabitqlib does not repair an existing index. Rebuild the index after upgrading and to remove deleted rows.

### torch

```yaml
torch:
    safetensors: stores vectors using the safetensors format - defaults
                 to NumPy array storage if quantization is disabled
    quantize:
        type: quantization type (fp4, nf4, int8)
        blocksize: quantization block size parameter
```

The Torch backend is a k-nearest neighbors backend like NumPy. It supports GPU-enabled operations. It also has support for quantization which enables fitting larger arrays into GPU memory.

When quantization is enabled, vectors are _always_ stored in safetensors. _Note that macOS support for quantization is limited._

### turbovec

```yaml
turbovec:
    bitwidth: number of bits to store each vector dimension as. Supports 2, 3 or 4.
```

The [turbovec](https://github.com/RyanCodrai/turbovec) backend is a k-nearest neighbors backend powered by the [TurboQuant algorithm](https://arxiv.org/abs/2504.19874).

### zvec

```yaml
zvec:
    index: index type (hnsw|hnswrabitq|flat|ivf|ivfrabitq|diskann) - defaults
           to hnsw
    efconstruction: ef_construction param for HNSW indexes (int) - defaults to 200
    m: number of HNSW links per element (int) - defaults to 50
    efsearch: ef search param for HNSW indexes (int) - defaults to 300
    nlist: number of IVF cells for IVF indexes (int) - defaults to
           min(4 * sqrt(embeddings count), embeddings count / 39)
    nprobe: nprobe search param for IVF indexes (int) - defaults to 10
    nbits: number of RaBitQ quantization bits per dimension (int) - defaults to 7
    refine: rescore RaBitQ results with the stored vectors (boolean) - defaults
            to true
    maxdegree: max_degree param for DiskAnnIndexParam (int) - defaults to 100
    listsize: list_size param for DiskAnnIndexParam (int) - defaults to 50
    searchlistsize: list_size param for DiskAnnQueryParam (int) - defaults to 300
    datatype: vector data type (fp32|fp16|int8) - defaults to fp32
```

The [zvec](https://github.com/alibaba/zvec) backend is an embedded, path-based vector index. `index` selects the [vector index](https://zvec.org/en/docs/db/concepts/vector-index/) type. `efconstruction`, `m` and `efsearch` apply to `hnsw` and `hnswrabitq` indexes. `nlist` and `nprobe` apply to `ivf` and `ivfrabitq` indexes. `nbits` and `refine` apply to `hnswrabitq` and `ivfrabitq` indexes. Without `refine`, RaBitQ scores are estimates rather than inner products. `maxdegree`, `listsize` and `searchlistsize` apply to `diskann` indexes. `datatype` sets the vector data type; `int8` stores integer vectors, so the embeddings must already be integers. `ivf` and `diskann` indexes accept `fp32` and `fp16`. `hnswrabitq` and `ivfrabitq` indexes accept `fp32` vectors with 64 to 4095 dimensions. The sparse backend (`zvecsparse`) accepts `fp32` (default) and `fp16`, with `hnsw` and `flat` indexes.

### pgvector
```yaml
pgvector:
    url: database url connection string, alternatively can be set via
         ANN_URL environment variable
    schema: database schema to store vectors - defaults to being
            determined by the database
    table: database table to store vectors - defaults to `vectors`
    precision: vector float precision (half or full) - defaults to `full`
    efconstruction:  ef_construction param (int) - defaults to 200
    m: M param for init_index (int) - defaults to 16
    efsearch: ef_search param (int) - defaults to 40, raised to the search
              limit up to a maximum of 1000
```

The pgvector backend stores embeddings in a Postgres database. HNSW index scans return at most `ef_search` rows, so the value used for each search is at least the search limit. See the [pgvector documentation](https://github.com/pgvector/pgvector-python?tab=readme-ov-file#sqlalchemy) for more information on these parameters. See the [SQLAlchemy](https://docs.sqlalchemy.org/en/20/core/engines.html#database-urls) documentation for more information on how to construct url connection strings.

### sqlite
```yaml
sqlite:
    quantize: store vectors with x-bit precision vs 32-bit (boolean|int)
              true sets 8-bit precision, false disables, int sets specified
              precision
    table: database table to store vectors - defaults to `vectors`
```

The SQLite backend stores embeddings in a SQLite database using [sqlite-vec](https://github.com/asg017/sqlite-vec). This backend supports 1-bit and 8-bit quantization at the storage level.

See [this note](https://alexgarcia.xyz/sqlite-vec/python.html#macos-blocks-sqlite-extensions-by-default) on how to run this ANN on MacOS.
