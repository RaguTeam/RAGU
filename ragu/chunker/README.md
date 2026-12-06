# Module: ragu.chunker

## Role in RAGU Pipeline

`ragu.chunker` is the first stage of the RAGU indexing pipeline. It transforms raw documents into `Chunk` objects that can be sent to artifact extraction, vector storage, and naive retrieval.

Pipeline position:

```text
documents -> chunker -> List[Chunk] -> extraction / graph builder / chunk vector index
```

## Overview

The module exists to give the rest of RAGU stable text units with deterministic IDs. Every chunk stores its text, order inside the source document, source document ID, and optional token count. `KnowledgeGraph.build_from_docs()` uses the configured chunker before running extraction. If no chunker is configured, each input document is treated as one chunk.

## Key Components

### Chunk

Dataclass from `ragu.chunker.types`.

- Purpose: immutable-ish text unit passed between indexing and retrieval stages.
- Important fields: `content`, `chunk_order_idx`, `doc_id`, `num_tokens`.
- ID behavior: `id` is generated in `__post_init__` from `content` with prefix `chunk-`.

### BaseChunker

Abstract interface for chunkers.

- Purpose: standardizes `split(documents) -> list[Chunk]`.
- Used by: `KnowledgeGraph` and `InMemoryGraphBuilder`.

`split()` and `__call__()` accept a single string or a `Sequence[str]`, including
lists and tuples. `a_split()` also accepts `Document` instances and mixed
sequences of strings and documents. All methods return `list[Chunk]`.

### SimpleChunker

Sentence-aware fixed-size chunker.

- Purpose: split text by `razdel.sentenize`, then merge sentences until `max_chunk_size` characters.
- Important parameters: `max_chunk_size`, `overlap`.
- The character limit includes overlap. Oversized sentences are split at word
  boundaries, with character splitting for words that exceed the available space.
  The size must be positive and `0 <= overlap < max_chunk_size`.

```python
import asyncio
from ragu.chunker.types import Chunk
from ragu.chunker import SimpleChunker

documents = [
    "First document",
    "Second document"
]

async def main():
    chunker = SimpleChunker(max_chunk_size=512, overlap=0)
    chunks: list[Chunk] = chunker(documents)

    print(chunks)

asyncio.run(main())
```

### SemanticTextChunker

Sentence-transformer based semantic splitter.

- Purpose: split by sentence boundaries and recursively separate less similar sentence spans.
- Important parameters: `model_name`, `max_chunk_size`, `device`.
- The token budget includes special tokens. A sentence that exceeds it is split
  at word boundaries, falling back to Unicode character boundaries for long words.
  A budget that cannot fit any text prefix with its special tokens raises `ValueError`.
- External dependency: `sentence_transformers`.

```python
import asyncio
from ragu.chunker.types import Chunk
from ragu.chunker import SemanticTextChunker

documents = [
    "First document",
    "Second document"
]

async def main():
    chunker = SemanticTextChunker(
        model_name="",
        max_chunk_size=1024,
        device="cuda:0"
    )
    chunks: list[Chunk] = chunker(documents)

    print(chunks)

asyncio.run(main())
```

### SmartSemanticChunker

Wrapper around `smart_chunker.SmartChunker`.

- Purpose: use a reranker-based algorithm for long-document chunking.
- Important parameters: `reranker_name`, `max_chunk_length`, `minibatch_size`, `device`.
- External dependency: `smart_chunker`.

```python
import asyncio
from ragu.chunker.types import Chunk
from ragu.chunker import SmartSemanticChunker

documents = [
    "First document",
    "Second document"
]

async def main():
    chunker = SmartSemanticChunker(
        max_chunk_length=1024,
        minibatch_size=16
        # And more parameter
    )
    chunks: list[Chunk] = chunker(documents)

    print(chunks)

asyncio.run(main())
```

### MarkdownChunker, RecursiveMarkdownChunker, SemanticMarkdownChunker

Chunkers for MinerU Markdown in `ragu.chunker.markdown_chunkers` (require `chonkie` and `markdown-it-py`; the semantic one also `sentence-transformers`).

- Tables, display formulas, code and images are cut out of the text into `TableChunk`, `FormulaChunk`, `CodeChunk` and `ImageChunk`.
- Inline code remains literal text within its Markdown block; formulas, tables and image examples inside it are not extracted as objects. Unmatched backticks do not shield objects in a following heading, list item or paragraph.
- The rest is divided into sections by `#` / `##` headings and split by chonkie `RecursiveChunker` or `SemanticChunker` into `TextChunk`.
- `metadata`: `document_title` and `section`; objects also get `caption` (from `structured_content.json`) and `description`.
- `to_embed()` returns the text for the embedding model, `to_llm()` the text for the answer context.
- Chunks keep the document order: text is split independently before and after each object.
- `split()` writes a placeholder `description`; `await a_split()` with `llm=` generates it with the model (images are sent as pictures).
- Local images attached during `a_split()` must resolve inside the document folder, including symlink targets; paths outside it raise `ValueError`. Missing images use a text-only request.
- `Document.from_mineru(folder)` loads `markdown.md` and `structured_content.json`.
  Generate these files with the standalone [preprocessing tool](../../tools/preprocess/README.md);

Example: [`examples/preprocessing/markdown_chunking_example.ipynb`](../../examples/preprocessing/markdown_chunking_example.ipynb).

## Data Flow

Input: `str` or `list[str]` documents.

Output: `list[Chunk]`.

Used by:

- `ragu.graph.KnowledgeGraph.build_from_docs`
- `ragu.graph.InMemoryGraphBuilder.extract_graph`
- `ragu.triplet` extractors
- `ragu.graph.Index.upsert_chunks`
- `ragu.search_engine.NaiveSearchEngine`

## Usage Examples

### Example 1 - Minimal usage

```python
from ragu.chunker import SimpleChunker

chunker = SimpleChunker(max_chunk_size=120, overlap=20)
chunks = chunker.split("Python was created by Guido van Rossum. It is widely used.")

for chunk in chunks:
    print(chunk.id, chunk.doc_id, chunk.chunk_order_idx, chunk.content)
```

### Example 2 - Pipeline usage

```python
import asyncio

from ragu import BuilderArguments, KnowledgeGraph, SimpleChunker
from ragu.models.embedder import EmbedderOpenAI
from ragu.models.openai import CachedAsyncOpenAI


async def main():
    client = CachedAsyncOpenAI(
        base_url="https://api.openai.com/v1",
        api_key="dummy-api-token",
    )
    embedder = EmbedderOpenAI(
        client=client,
        model_name="text-embedding-3-small",
        dim=1536,
    )
    graph = KnowledgeGraph(
        llm=None,
        embedder=embedder,
        chunker=SimpleChunker(max_chunk_size=80),
        builder_settings=BuilderArguments(build_only_vector_context=True),
    )

    await graph.build_from_docs([
        "RAGU builds knowledge graphs from text.",
        "Naive search uses chunk vectors.",
    ])

    chunk_ids = await graph.index.chunks_kv_storage.all_keys()
    chunks = await graph.get_chunks(chunk_ids)
    print([chunk.content for chunk in chunks if chunk])


asyncio.run(main())
```

## Integration Points

- Extraction: `BaseArtifactExtractor.extract()` receives `Chunk` instances and writes `source_chunk_id` into entities and relations.
- Storage: `Index.upsert_chunks()` stores chunk metadata in KV storage and dense/sparse embeddings in vector storage.
- Retrieval: `GraphRetriever.query_chunks()` resolves vector hits back into `Chunk` objects for `NaiveSearchEngine`.
- Settings: chunkers do not use global storage settings directly; `KnowledgeGraph` controls where chunk outputs are persisted.

## Configuration

- `SimpleChunker(max_chunk_size, overlap=0)`: character budget and optional character overlap.
- `SemanticTextChunker(model_name, max_chunk_size, device="cuda:0")`: sentence-transformer model and token budget.
- `SmartSemanticChunker(...)`: reranker model, tokenizer callables, device, `max_chunk_length`, and batching.

## Dependencies

Internal:

- `ragu.chunker.types.Chunk`
- `ragu.utils.ragu_utils.compute_mdhash_id`

External:

- `razdel`
- `tqdm`
- `nltk`
- `numpy`
- `chonkie`
- `markdown-it-py`
- optional `sentence_transformers`
- optional `smart_chunker`

## Notes / Pitfalls

- `Chunk.id` is content-derived. Duplicate chunk text across documents produces the same ID and is deduplicated by `KnowledgeGraph.build_from_docs()`.
- `doc_id` is currently derived from the whole document hash inside chunkers.
- `SimpleChunker.max_chunk_size` is measured in characters, not tokens.
- Semantic chunkers load local ML models and may require GPU-compatible configuration.

### Typed chunk persistence

`Chunk.to_dict()` / `Chunk.from_dict()` preserve the chunk ID, concrete type,
source references and metadata. Untyped legacy records load as `Chunk`.
Markdown object IDs depend on the document, object type and content; identical objects in one document share an ID.
`BaseChunker.a_split(documents)` provides the async pipeline entry point.
Its default implementation delegates string batches to `split()`. It splits
`Document` inputs individually and preserves their document IDs; subclasses
override it when they need asynchronous operations, such as LLM calls.
The graph filters previously processed documents before calling the chunker;
chunkers do not accept or manage storage identifiers.
Public document and chunk types and Markdown chunkers are exported from
`ragu.chunker` and `ragu`.

For tables and formulas represented as graph entities, see
[table and formula metanodes](../graph/README.md#table-and-formula-metanodes).
