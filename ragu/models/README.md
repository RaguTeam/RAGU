# Module: ragu.models

## Role in RAGU Pipeline

`ragu.models` provides the model abstractions and network layer used by every
LLM-driven stage of RAGU: chat completion (extraction, summarization, answering)
and embedding (vector indexing and retrieval). It also ships sparse embedders
for hybrid search and scorers for reranking.

Pipeline position:

```text
prompt/Chunk/query -> LLM / Embedder / SparseEmbedder / Scorer -> CachedAsyncOpenAI -> API
```

## Overview

The module separates **interface level** (`LLM`, `Embedder`, `Scorer`,
`SparseEmbedder`) from **network level** (`CachedAsyncOpenAI`). Interfaces are
the argument types consumed by RAGU components; the network client handles
caching, retries, rate limiting, and the OpenAI-compatible HTTP calls. A single
`CachedAsyncOpenAI` instance can be shared between an `LLMOpenAI` and an
`EmbedderOpenAI`, or they can use separate clients (see Configuration).

## Key Components

### LLM and LLMOpenAI

`LLM` is the abstract chat-completion interface used by extractors,
summarizers, and search engines. `LLMOpenAI` is the OpenAI-compatible
implementation.

- Purpose: render prompts to OpenAI messages and return text, Pydantic
  structured output, or streamed text deltas.
- Important methods: `chat_completion`, `batch_chat_completion`,
  `stream_chat_completion`.
- Important parameters: `client` (`CachedAsyncOpenAI`), `model_name`.

```python
from ragu.models.llm import LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI

client = CachedAsyncOpenAI(
    base_url="https://api.openai.com/v1",
    api_key="dummy-api-token",
)
llm = LLMOpenAI(client=client, model_name="gpt-4o-mini")
```

Streaming is text-only and bypasses response caching. Use regular
`chat_completion` / `batch_chat_completion` for structured Pydantic output.

```python
async for delta in llm.stream_chat_completion([
    {"role": "user", "content": "Answer briefly: what is RAG?"},
]):
    print(delta, end="")
```

#### Reasoning and provider-specific options

`CachedAsyncOpenAI` forwards `reasoning_effort` and `extra_body` for plain-text,
structured-output, tool-calling, batch, and streaming chat requests. The model
and server must support the selected options; RAGU does not validate
provider-specific values.

For an OpenAI-compatible provider, set a constructor default and override it for
a specific request when needed:

```python
llm = LLMOpenAI(
    client=client,
    model_name="reasoning-model",
    reasoning_effort="high",
)
result = await llm.chat_completion(
    [{"role": "user", "content": "Solve the problem."}],
    reasoning_effort="low",
)
```

For vLLM chat-template settings, use `extra_body`:

```python
llm = LLMOpenAI(
    client=client,
    model_name="reasoning-model",
    extra_body={"chat_template_kwargs": {"enable_thinking": True}},
)
result = await llm.chat_completion(
    [{"role": "user", "content": "Answer without extended reasoning."}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
```

Per-call values override constructor values. `extra_body` is replaced as a
whole, not merged recursively, so a per-call dictionary must contain every
provider-specific field needed by that request. The RAGU-managed fields
`response_format`, `tools`, and `tool_choice` cannot be overridden through
`extra_body`.

Reasoning options are included in response-cache keys. Responses with different
reasoning settings therefore use different cache entries. These options control
generation only: chat results still contain final `content` or a validated
Pydantic object, and streaming still yields only content deltas, not reasoning
text.

### Embedder and EmbedderOpenAI

`Embedder` is the abstract embedding interface. `EmbedderOpenAI` is the
OpenAI-compatible implementation.

- Purpose: produce dense vectors for entities, relations, chunks, and queries.
- All input texts are **automatically truncated** to the token limit before the
  API call (see [`ragu/common/README.md`](../common/README.md)).
- Important parameters of `EmbedderOpenAI`:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `client` | `CachedAsyncOpenAI` instance (required) | — |
| `model_name` | Embedding model ID (required) | — |
| `dim` | Embedding dimension; auto-detected via `initialize()` if omitted | `None` |
| `batch_size` | Max texts per single API call | `500` |
| `max_concurrent_batches` | Max concurrent batch API calls | `5` |
| `embedder_token_limit` | Max tokens per input text (overrides `Settings`) | `None` |
| `tokenizer_backend` | `"tiktoken"` or `"local"` (overrides `Settings`) | `None` |
| `tokenizer_name` | Tokenizer model ID (overrides `Settings`) | `None` |

```python
from ragu.models.embedder import EmbedderOpenAI

embedder = EmbedderOpenAI(
    client=client,
    model_name="text-embedding-3-large",
    dim=3072,
)
await embedder.initialize()  # optional; auto-detects dim if not set
```

### CachedAsyncOpenAI

Network-level client shared by `LLMOpenAI` and `EmbedderOpenAI`. Controls
caching, retries, rate limiting, timeouts, streaming chat completions, and an
optional debug store for failed requests. This is the canonical reference for
client configuration; the main README and the docs link here instead of
duplicating it.

| Parameter | Description | Default |
|-----------|-------------|---------|
| `base_url`, `api_key` | OpenAI-compatible endpoint credentials | — |
| `rate_max_simultaneous` | Max concurrent in-flight requests | `None` (unlimited) |
| `rate_max_per_minute` | Max requests per minute | `None` (unlimited) |
| `rate_min_delay` | Min seconds between request starts | `None` |
| `retry_times_sec` | Retry wait schedule on transient errors | `(2, 4, 8)` |
| `embed_timeout` | Per-request timeout for embedding calls (seconds) | `60.0` |
| `cache` | Cache directory path. When `None`, falls back to `Settings.cache_path` (also `None` by default → caching disabled). An explicit value (incl. in-memory `{}`) always takes precedence. | `None` |
| `debug_errors_storage` | Directory for dumping failed request payloads. When `None`, falls back to `Settings.debug_errors_path` (also `None` by default). | `None` |

> **Tip:** instead of passing `cache=` to every client, set a process-wide
> default once via `Settings.cache_path = "./my_cache"` (and similarly
> `Settings.debug_errors_path`). The cache path must be a **stable, long-lived
> directory independent of `Settings.storage_folder`** (which is per-run). See
> `ragu/common/README.md` for the invalidation caveats.

#### Shared client (simpler, works for most cases)

```python
client = CachedAsyncOpenAI(
    base_url="https://api.openai.com/v1",
    api_key="sk-...",
    rate_max_simultaneous=10,
    rate_max_per_minute=100,
    cache="./llm_cache",
)

llm = LLMOpenAI(client=client, model_name="gpt-4o-mini")
embedder = EmbedderOpenAI(client=client, model_name="text-embedding-3-large", dim=3072)
```

Rate limiting is shared between all models that use the same client instance.
This is convenient for small-to-medium workloads.

#### Separate clients for LLM and embedder (large corpora)

When processing large corpora (thousands of entities and relations), LLM calls
(slow, seconds per request) and embedding calls (fast but numerous) compete for
the same connection pool and rate limiter. Using separate clients isolates
their resources.

```python
llm_client = CachedAsyncOpenAI(
    base_url="https://api.openai.com/v1",
    api_key="sk-...",
    rate_max_simultaneous=5,
    rate_max_per_minute=60,
    retry_times_sec=(4, 8, 16),
    cache="./llm_cache",
)

embed_client = CachedAsyncOpenAI(
    base_url="https://api.openai.com/v1",  # can be a different provider
    api_key="sk-...",
    rate_max_simultaneous=20,
    rate_max_per_minute=500,
    embed_timeout=60.0,
    cache="./embed_cache",
)

llm = LLMOpenAI(client=llm_client, model_name="gpt-4o-mini")
embedder = EmbedderOpenAI(
    client=embed_client,
    model_name="text-embedding-3-large",
    dim=3072,
    batch_size=500,
    max_concurrent_batches=5,
)
```

**When a shared client is sufficient:**

- Small to medium documents (up to ~1000 entities/relations).
- Generous API provider rate limits.
- LLM and embedder on the same endpoint.

**When separate clients are recommended:**

- Large corpora (thousands of entities and relations).
- Strict API rate limits (low RPM).
- LLM and embedder on different providers or endpoints.
- You need independent scaling of LLM vs. embedding throughput.

### Batch embedding

`EmbedderOpenAI` uses API-level batching by default: texts are grouped into
sub-batches (default 500 texts per batch) and sent to the `/embeddings` endpoint
as `input=[t1, t2, ...]` in a single HTTP request. This dramatically reduces the
number of HTTP requests compared to sending one text per request. A semaphore
(`max_concurrent_batches`, default 5) limits the number of concurrent batch API
calls, preventing connection-pool exhaustion.

### Sparse embedders (BM25, BM42, SPLADE)

`SparseEmbedder` is the abstract sparse-vector interface. Concrete
implementations are `BM25` (FastEmbed BM25, no API calls), `BM42` (FastEmbed
BM42), and `SPLADE`. Sparse embeddings power hybrid retrieval in
`QdrantVectorDBStorage`. See [`ragu/storage/vdb_storage_adapters/README.md`](../storage/vdb_storage_adapters/README.md)
for pairing sparse embedders with a hybrid vector backend.

### Scorer (rerankers)

`Scorer` is the abstract reranker interface. Implementations are `ScorerOpenAI`
(Cohere/OpenAI-compatible reranker API) and `ScorerCrossEncoder`
(local `sentence_transformers.CrossEncoder`). Scorers are optional and used by
search engines to rerank retrieved chunks.

### Entity alignment deciders

`EntityDecider` is the abstract policy consumed by `EntityAligner`
(`ragu.graph.entity_alignment`): given a source entity and candidate entities,
it decides which candidates denote the same real-world entity.

- `LLMEntityAlignmentDecider` delegates the judgment to a generic LLM: one
  structured-output completion for all candidates.
- `FridaEntityDecider` asks a FRIDA-Decisions-style model
  (`HTTPDecisionClient`) one `noul` question per candidate. The state carries
  only the source entity without its internal ID, the candidate name and
  description are embedded in the instruction (`instruction_template`, `{name}`
  and optional `{description}` placeholders), and `candidate_entities` stays
  empty. One request per candidate is required: the deployed `frida_jev`
  model does not discriminate candidates sent in a single batched request, so
  batched positional instructions must not be used.

| Parameter | Description | Default |
|-----------|-------------|---------|
| `decider_client` | `DecisionClient` (typically `HTTPDecisionClient`) | — |
| `threshold` | Minimum `noul` probability to accept a candidate | `0.5` |
| `instruction_template` | `noul` question template with a `{name}` placeholder and an optional `{description}` placeholder; defaults to the built-in template for `Settings.language` (`RU_FRIDA_INSTRUCTION_TEMPLATE` for Russian, `EN_FRIDA_INSTRUCTION_TEMPLATE` otherwise) | `None` |
| `criteria` | Optional option-to-description map added to the question | `None` |

`HTTPDecisionClient` parameters:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `url` | Full URL of the decision endpoint | — |
| `model_name` | Model identifier that enables the FRIDA vLLM `model/data` envelope | `None` |
| `api_key` | Bearer token sent in the `Authorization` header | `None` |
| `headers` | Additional HTTP headers | `None` |
| `timeout` | Per-request timeout in seconds | `60.0` |
| `client` | Externally managed `httpx.AsyncClient` | `None` |
| `max_simultaneous` | Maximum number of in-flight requests; the excess is queued on an internal semaphore | `None` (unbounded) |

`EntityAligner` runs decider calls for all candidate entities in parallel,
and `FridaEntityDecider` sends one request per candidate — set
`max_simultaneous` on the client to bound the in-flight load on the decision
service (e.g. vLLM).

```python
from ragu.graph.entity_alignment import EntityAligner
from ragu.models.decision_client import HTTPDecisionClient
from ragu.models.decisions import FridaEntityDecider

client = HTTPDecisionClient(
    url="http://frida-host:8003/pooling",
    model_name="frida_jev",
    max_simultaneous=8,
)
decider = FridaEntityDecider(client, threshold=0.5)
aligner = EntityAligner(embedder=embedder, decider=decider)
```

**Threshold calibration.** With the per-candidate request shape, measured
`noul` probabilities on the deployed model separate cleanly: same/alias pairs
score ≈ 0.7–0.95, different entities ≈ 0.1–0.5. A `threshold` of `0.5` is
acceptable; `0.8` rejects true aliases. The request shape and the language of
the instruction materially affect discrimination — run
`await decider.calibrate(entity)` once per deployment to fail loudly when the
model stops separating the two control probes.

## Data Flow

Input: prompt messages (LLM), text or batched texts (Embedder/SparseEmbedder),
query+documents pairs (Scorer).

Output: chat completions (text or Pydantic objects), dense vectors, sparse
vectors, relevance scores.

Used by:

- `ragu.triplet` extractors (LLM)
- `ragu.graph` summarizers and community detection (LLM, Embedder)
- `ragu.graph.Index` (Embedder, optional SparseEmbedder)
- `ragu.search_engine` (LLM, Embedder, optional Scorer)

## Integration Points

- `ChatMessages.to_openai()` produces the payloads consumed by `LLMOpenAI`.
- `Index` embeds entity/relation/chunk text before vector upsert.
- `GraphRetriever` uses the embedder to build query vectors.
- Sparse embedders must be paired with a vector backend configured for sparse
  vectors.

## Configuration

Client and rate-limiting parameters are documented in the `CachedAsyncOpenAI`
table above (the canonical reference). Token-limit and tokenizer defaults are
centralized in `Settings` — see [`ragu/common/README.md`](../common/README.md).

## Dependencies

Internal:

- `ragu.common.logger`
- `ragu.common.global_parameters.Settings`
- `ragu.utils.token_truncation.TokenTruncation`

External:

- OpenAI Python SDK (`openai`)
- `tenacity` (transient-error retries)
- `diskcache` (response cache and debug store)
- `tiktoken` (optional, for `"tiktoken"` tokenizer backend)
- `fastembed` (sparse embedders `BM25`, `BM42`)
- `sentence_transformers` (optional, `ScorerCrossEncoder` and local tokenizers)

## Debugging

Enable debug logging and dump failed requests to disk:

```python
import os
import sys

from ragu.common.logger import logger
from ragu.models.openai import CachedAsyncOpenAI

logger.remove()
logger.add(sys.stdout, level="DEBUG")

client = CachedAsyncOpenAI(
    base_url=os.environ["OPENAI_BASE_URL"],
    api_key=os.environ["OPENAI_API_KEY"],
    rate_min_delay=2,
    rate_max_simultaneous=10,
    retry_times_sec=(4, 8),
    cache="./llm_cache",
    debug_errors_storage="./llm_debug",
)
```

On error you can open the corresponding request:

```python
from ragu.utils.ragu_utils import get_disk_cache

index = get_disk_cache("./llm_debug")
info = index["1772078734557794672"]
print(list(info["kwargs"]))
print(info["kwargs"]["output_schema"])
print(info["kwargs"]["conversation"][0]["content"])
```

And re-run it, passing the schema class again:

```python
result = await client._uncached_raw_chat_completion(
    **{**info["kwargs"], "output_schema": MySchema},
)
```

## Notes / Pitfalls

- Rate limiting is **per client instance**. Models sharing a client share the
  limiter; models on separate clients are isolated.
- `CachedAsyncOpenAI` sets `max_retries=0` on the underlying `AsyncOpenAI` and
  handles retries itself via `tenacity` and `retry_times_sec`.
- `EmbedderOpenAI` truncates input before embedding; a too-small
  `embedder_token_limit` silently changes vector quality.
- `embed_timeout` only applies to embedding requests, not chat requests.
- For local GPU serving (e.g. vLLM) lower `batch_size` and
  `max_concurrent_batches` to avoid OOM — the defaults (500 / 5) target cloud
  APIs.
