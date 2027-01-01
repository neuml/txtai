# Multi-vector

Enable stored token vectors via the `multivector` parameter. `Embeddings` owns this optional component alongside ANN, scoring, indexes and graph. `Embeddings.search` uses it when there is no ANN or sparse scoring index. When either is present, search uses those indexes.

A dictionary or `true` enables the component. `false`, `null` and `0` disable it. `true` and `{}` use `LateEncoder` defaults.

Enabling the component also implicitly disables the [defaults](../general#defaults) setting for vector search.

## backend
```yaml
backend: numpy|torch|custom
```

Sets the multi-vector backend. Defaults to `numpy`.

The `torch` backend keeps int8 token rows and fp16 scales on the encoder's device, selected by `multivector.gpu`. Offsets remain CPU int64 arrays. New rows are quantized on CPU before transfer. The complete token bank must fit on the device. Appending rows can allocate a larger buffer while the old rows remain live, and deleting rows compacts the arrays. These operations need temporary device capacity; allocation errors propagate without a host fallback.

```python
multivector={"backend": "torch", "path": "neuml/colbert-bert-tiny"}
```

Both backends read and write the same safetensors schema. To switch a saved index, pass the desired backend in the `multivector` load configuration. Loaded rows support subsequent upserts and deletes.

Add custom multi-vector storage engines via setting this parameter to the fully resolvable class string, such as `txtai.multivector.NumPy`. Custom stores extend `txtai.multivector.MultiVector`.

## path
```yaml
path: model path
```

Sets the late interaction model path. Defaults to `colbert-ir/colbertv2.0`, independently of the primary embeddings model.

## gpu
```yaml
gpu: boolean|int|string|device
```

Sets the encoder device. Defaults to automatic device selection.

## method
```yaml
method: model pooling method
```

Sets the pooling implementation passed to `LateEncoder`. When omitted, the model configuration determines it.

## tokenizer
```yaml
tokenizer: tokenizer options
```

Sets tokenizer options passed to the encoder.

## maxlength
```yaml
maxlength: int
```

Sets the encoder token length limit.

## vectors
```yaml
vectors: additional model arguments
```

Sets model arguments passed to the late encoder. `muvera` and `lemur` are disabled by `LateEncoder` to retain token rows.

## Usage
```python
from txtai import Embeddings

embeddings = Embeddings(
    content=True,
    dense=True,
    multivector={"path": "neuml/colbert-bert-tiny", "gpu": False},
)
embeddings.index(["lottery ticket", "ice shelf"])
results = embeddings.search("lottery ticket", 20)
ids = [row["id"] for row in results]
scores = embeddings.multivector.score("lottery ticket", ids, limit=5)
```

`dense=True` loads the default dense model for the ANN search. A top-level `path` works the same way.

## Candidate scoring

With content disabled, use `ids = [uid for uid, _ in results]`. `score` returns `(id, score)` pairs in descending order. Unknown, deleted and non-text ids are omitted. The component uses the late encoder's mean MaxSim over true query tokens.

When reranking supplied ids, the query is encoded once and up to 128 candidate slots are scored at a time. The `numpy` backend scores rows without padding. The `torch` backend pads each batch to the longest document in that batch, so a long document only increases the padding for the candidates scored alongside it.

A positive `limit` returns the best matches across all batches. The component keeps one scalar score per eligible candidate until it selects the global top results. With `limit=None`, it returns all scored candidates, including zero or negative scores.

When multiple indexed sections share an external id, each section is scored separately. That id can appear more than once in the results.

## Search

`embeddings.multivector.search(query, limit=None)` computes exact MaxSim over every document with stored rows. Its cost grows with the number of stored documents. Stored token rows are scored in batches, with NumPy for the `numpy` backend and on the encoder's device for the `torch` backend.

It returns `(id, score)` pairs in descending order and omits deleted and non-text documents. `limit=None` returns all results. This works with content enabled or disabled.

```python
scores = embeddings.multivector.search("lottery ticket", limit=5)
```

A component-only index omits a top-level `path` and `dense`. `Embeddings.search` and `batchsearch` use exact MaxSim and omit non-positive scores. SQL `similar()` queries are supported when content storage is enabled.

```python
embeddings = Embeddings(
    content=True,
    multivector={"path": "neuml/colbert-bert-tiny", "gpu": False},
)
embeddings.index(["lottery ticket", "ice shelf"])
results = embeddings.search("lottery ticket")
```

## Storage

The component stores per-row symmetric int8 token values, one fp16 scale per row and int64 offsets marking where each document's token rows start and end. It saves one `multivector` safetensors file containing `tokens` (int8), `scales` (float16) and `offsets` (int64).

The component follows index, upsert, delete, reindex, save, load and close. Archive and cloud saves include the file. Loading reads the arrays in full and creates the encoder. Indexing also encodes text with the late interaction model. Non-text objects occupy empty token slots, and lists of text tokens are joined with spaces.

The multi-vector component counts as top-level indexing. Empty text is encoded as empty text, and a document with neither text nor an object consumes no vector slot. When no top-level index is enabled, `Transform` substitutes the document id for empty text.

When the key is absent or disabled, no component file is saved. The component loads its own encoder and scans the id mapping when content is disabled.
