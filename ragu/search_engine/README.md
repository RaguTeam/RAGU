# Module: ragu.search_engine

## Role in RAGU Pipeline

`ragu.search_engine` is the query layer. It consumes an already built `KnowledgeGraph`, retrieves context with one or more strategies, and optionally asks an LLM to synthesize an answer.

Pipeline position:

```text
KnowledgeGraph + query -> retrieval context -> LLM answer
```

## Overview

The module separates retrieval strategy from indexing. All engines share `BaseEngine`, the async `search()` for retrieval-only calls, the async `query()` for retrieval plus complete answer generation, and `stream_query()` for retrieval plus streamed text generation where supported. For many queries at once, every engine also exposes async `batch_search()` / `batch_query()`, which run retrieval concurrently and — for the leaf engines (Local, Naive, Global) — route answer generation through a single `llm.batch_chat_completion` call. `search()`, `query()`, `batch_search()`, and `batch_query()` are coroutines (await them); `stream_query()` returns an async iterator. The `a_search` / `a_query` names are kept as backward-compatible async aliases that delegate to `search` / `query`.

## Key Components

### BaseEngine

Abstract base for query engines.

- Purpose: stores LLM and context truncation settings.
- Important methods: `search`, `query`, `stream_query`.
- Batch methods (all async): `batch_search`, `batch_query`.
  They take a `list[str]` of queries and return a result list **aligned by position** with the
  input. They are fail-fast: the first failing query aborts the whole batch and raises.
- Backward-compatible async aliases: `a_search`, `a_query` delegate to `search` / `query`.


### SearchEngineRetrieve

Base dataclass for retrieval-only results.

- Purpose: carries `query`, engine-specific `result`, and `metrics`.
- Important method: `to_text()`.

```python
from ragu.search_engine.naive_search import NaiveSearchResult, NaiveSearchRetrieve

retrieval = NaiveSearchRetrieve(
    query="What is RAGU?",
    result=NaiveSearchResult(),
    metrics={"chunks": []},
)

print(retrieval.to_text())
```

### SearchEngineResponse

Generated answer container.

- Purpose: carries `query`, `response`, `retrieval`, and optional `payload`.

```python
from ragu.search_engine.base_engine import SearchEngineResponse
from ragu.search_engine.naive_search import NaiveSearchResult, NaiveSearchRetrieve

retrieval = NaiveSearchRetrieve(query="What is RAGU?", result=NaiveSearchResult())
response = SearchEngineResponse(
    query="What is RAGU?",
    response="RAGU is a GraphRAG engine.",
    retrieval=retrieval,
)

print(str(response))
```

### SearchEngineStreamEvent

Incremental generated-answer event returned by `stream_query()`.

- Purpose: carries `query`, the already retrieved `retrieval` context, generated
  text `delta`, and optional `payload`.
- Streaming is text-only; use `query()` for structured Pydantic responses.

```python
from ragu import SearchEngineStreamEvent

async for event in engine.stream_query("What is RAGU?"):
    assert isinstance(event, SearchEngineStreamEvent)
    print(event.delta, end="")
```

### NaiveSearchEngine

Chunk-vector RAG.

- Purpose: retrieve chunk vectors directly, optionally rerank, then answer.
- Best for: document QA when graph extraction is not needed.
- Uses: `GraphRetriever.query_chunks`.

```python
from ragu import BuilderArguments, KnowledgeGraph, NaiveSearchEngine
from ragu.models.embedder import EmbedderOpenAI
from ragu.models.llm import LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI

client = CachedAsyncOpenAI(base_url="https://api.openai.com/v1", api_key="dummy-api-token")
llm = LLMOpenAI(client=client, model_name="gpt-4o-mini")
embedder = EmbedderOpenAI(client=client, model_name="text-embedding-3-small", dim=1536)
graph = KnowledgeGraph(
    llm=None,
    embedder=embedder,
    builder_settings=BuilderArguments(build_only_vector_context=True),
)
engine = NaiveSearchEngine(llm=llm, knowledge_graph=graph, embedder=embedder)

print(engine.language)
```

### LocalSearchEngine

Graph-neighborhood RAG.

- Purpose: retrieve relevant entities, then collect related relations, chunks, and community summaries.
- Best for: entity-centric questions and local factual neighborhoods.
- Uses: entity vector DB, graph edges, chunk KV, community summary KV.

```python
from ragu import KnowledgeGraph, LocalSearchEngine
from ragu.models.embedder import EmbedderOpenAI
from ragu.models.llm import LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI

client = CachedAsyncOpenAI(base_url="https://api.openai.com/v1", api_key="dummy-api-token")
llm = LLMOpenAI(client=client, model_name="gpt-4o-mini")
embedder = EmbedderOpenAI(client=client, model_name="text-embedding-3-small", dim=1536)
graph = KnowledgeGraph(llm=llm, embedder=embedder)
engine = LocalSearchEngine(llm=llm, knowledge_graph=graph, embedder=embedder)

print(engine.language)
```

### GlobalSearchEngine

Community-summary RAG.

- Purpose: evaluate all community summaries for query relevance and synthesize a global answer.
- Best for: broad questions that require corpus-level themes.
- Requires: community summaries built by `KnowledgeGraph`.

```python
from ragu import GlobalSearchEngine, KnowledgeGraph
from ragu.models.embedder import EmbedderOpenAI
from ragu.models.llm import LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI

client = CachedAsyncOpenAI(base_url="https://api.openai.com/v1", api_key="dummy-api-token")
llm = LLMOpenAI(client=client, model_name="gpt-4o-mini")
embedder = EmbedderOpenAI(client=client, model_name="text-embedding-3-small", dim=1536)
graph = KnowledgeGraph(llm=llm, embedder=embedder)
engine = GlobalSearchEngine(llm=llm, knowledge_graph=graph)

print(engine.language)
```

### DecisionGlobalSearchEngine

This engine uses existing community summaries from a built `KnowledgeGraph`.
It ranks reports by cosine similarity to the embedded query and asks a
[`DecisionClient`](../models/README.md#decisions-typed-questions-about-one-state)
to score each shortlisted query–report pair with a binary `relevant`
predicate. Reports with a relevance probability above the threshold advance
in descending probability order. Refused decisions are excluded. The engine
then generates meta-answers with `global_search_context`, ranks those with
positive ratings, and synthesizes the final answer with `global_search`. A
query with no retained meta-answers reaches synthesis with an empty context.

Pass `DecisionGlobalSearchParams` to configure the shortlist, relevance cutoff,
and number of reports used for meta-answers.

| Parameter | Default | Meaning |
|---|---:|---|
| `min_cluster_size` | `1` | Minimum number of entities in a community, using the same filter as `GlobalSearchEngine`. |
| `candidate_top_k` | `64` | Positive integer limit on reports sent for a relevance decision. `None` evaluates every eligible report. |
| `partial_answer_top_k` | `16` | Positive integer limit on reports sent for meta-answer generation. `None` uses every report above the threshold. |
| `relevance_threshold` | `0.5` | Value in `[0.5, 1.0]`. A report passes when its relevance probability is strictly greater than this value. |

Cosine ranking runs when a configured `candidate_top_k` is smaller than the
eligible report count.
The engine caches report embeddings in memory and refreshes them as stored
reports change. The `community_candidates` retrieval metric records each
candidate's ID, cosine similarity when calculated, relevance probability when
available, and whether it was selected for meta-answer generation.
`insight_community_ids` is aligned with the retained insights.

Use the configured `llm` and `embedder` with a graph that already contains
community reports. This async example uses a vLLM chat-completions endpoint for
the binary relevance decisions. Set the token IDs to the served model's `Yes`
and `No` tokens at the first assistant answer position. [Adapter requirements and other backends](../models/README.md#vllmdecisionclient)

```python
import os

from openai import AsyncOpenAI

from ragu import DecisionGlobalSearchEngine, DecisionGlobalSearchParams, VLLMDecisionClient

async with AsyncOpenAI(
    base_url=os.environ["RAGU_DECISION_BASE_URL"],
    api_key=os.environ["RAGU_DECISION_API_KEY"],
) as backend:
    decisions = VLLMDecisionClient(
        client=backend,
        yes_token_id=int(os.environ["RAGU_DECISION_YES_TOKEN_ID"]),
        no_token_id=int(os.environ["RAGU_DECISION_NO_TOKEN_ID"]),
    )
    engine = DecisionGlobalSearchEngine(
        llm=llm,
        knowledge_graph=knowledge_graph,
        embedder=embedder,
        decision_client=decisions,
        decision_model_name=os.environ["RAGU_DECISION_MODEL"],
    )
    params = DecisionGlobalSearchParams(candidate_top_k=32, partial_answer_top_k=8)
    result = await engine.query("Which themes recur across the documents?", params)
    print(result.response)
```

### MixSearchEngine

Ensemble engine.

- Purpose: run child engines and synthesize combined context or combined answers.
- Important parameter: `ensemble_responses`.

```python
from ragu import BuilderArguments, KnowledgeGraph, MixSearchEngine, NaiveSearchEngine
from ragu.models.embedder import EmbedderOpenAI
from ragu.models.llm import LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI

client = CachedAsyncOpenAI(base_url="https://api.openai.com/v1", api_key="dummy-api-token")
llm = LLMOpenAI(client=client, model_name="gpt-4o-mini")
embedder = EmbedderOpenAI(client=client, model_name="text-embedding-3-small", dim=1536)
graph = KnowledgeGraph(
    llm=None,
    embedder=embedder,
    builder_settings=BuilderArguments(build_only_vector_context=True),
)
naive = NaiveSearchEngine(llm=llm, knowledge_graph=graph, embedder=embedder)
mix = MixSearchEngine(llm=llm, engines=[naive])

print(len(mix.engines))
```

### QueryPlanEngine

Wraps any search engine and decomposes a complex query into dependent subqueries: each subquery is executed via the wrapped engine, intermediate answers are fed into subsequent subqueries, and the partial answers are synthesized into a final response. Useful for multi-hop questions that no single retrieval strategy can answer directly.

All plans are validated before any subquery is executed. Empty plans, duplicate
subquery IDs, unknown dependencies, and cycles raise `ValueError` in both batch
and streaming calls. Independent terminal subqueries are allowed: final
generation answers the **original question** using all completed subquery answers,
rather than selecting one terminal answer.

`query()` / `batch_query()` return a `SearchEngineResponse` with a
`QueryPlanRetrieve` in `retrieval`. Its `result` maps each subquery ID to the full
child `SearchEngineResponse`, including that subquery's retrieval and metadata.
The same mapping remains available in the final response's `payload`.

`stream_query()` executes all subqueries normally and streams only the final
synthesis through the shared LLM's `stream_chat_completion()`. It requires LLM
streaming support; the wrapped engine itself does not need `stream_query()`.
Each event carries the combined `QueryPlanRetrieve` and a `payload` containing
`answers` (all completed subquery responses) and `plan` (the validated plan).

The planner inherits the wrapped engine's tokenizer, context token budget, and
answer language (falling back to `Settings.language` if the engine has no language
attribute). The synthesis evidence is truncated to that context budget; complete
subquery responses remain available in `retrieval.result` and `payload`.
Final synthesis adds one LLM completion per original question, batched across
`batch_query()` inputs. Customize it with `update_prompt("query_plan_synthesis", ...)`.

```python
from ragu import BuilderArguments, KnowledgeGraph, NaiveSearchEngine, QueryPlanEngine
from ragu.models.embedder import EmbedderOpenAI
from ragu.models.llm import LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI

client = CachedAsyncOpenAI(base_url="https://api.openai.com/v1", api_key="dummy-api-token")
llm = LLMOpenAI(client=client, model_name="gpt-4o-mini")
embedder = EmbedderOpenAI(client=client, model_name="text-embedding-3-small", dim=1536)
graph = KnowledgeGraph(
    llm=None,
    embedder=embedder,
    builder_settings=BuilderArguments(build_only_vector_context=True),
)
engine = NaiveSearchEngine(llm=llm, knowledge_graph=graph, embedder=embedder)
planner = QueryPlanEngine(engine)

print(planner.get_prompt("query_decomposition").description)
```

## Data Flow

Input: query string, `KnowledgeGraph`, dense embedder, optional sparse embedder and reranker.

Output:

- `SearchEngineRetrieve` from `search`
- `SearchEngineResponse` from `query`
- `SearchEngineStreamEvent` deltas from `stream_query`

Used by: applications that need GraphRAG answers, retrieval diagnostics, or mixed retrieval strategies.

## Usage Examples

### Example 1 - Minimal usage

```python
import asyncio

from ragu import BuilderArguments, KnowledgeGraph, NaiveSearchEngine
from ragu.models.embedder import EmbedderOpenAI
from ragu.models.llm import LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI


async def main():
    client = CachedAsyncOpenAI(
        base_url="https://api.openai.com/v1",
        api_key="dummy-api-token",
    )
    llm = LLMOpenAI(client=client, model_name="gpt-4o-mini")
    embedder = EmbedderOpenAI(
        client=client,
        model_name="text-embedding-3-small",
        dim=1536,
    )
    graph = KnowledgeGraph(
        llm=None,
        embedder=embedder,
        builder_settings=BuilderArguments(build_only_vector_context=True),
    )
    await graph.build_from_docs(["Python is a programming language."])

    engine = NaiveSearchEngine(llm=llm, knowledge_graph=graph, embedder=embedder)
    retrieval = await engine.search("What is Python?")
    print(retrieval.result.chunks[0].content)


asyncio.run(main())
```

### Example 2 - Pipeline usage

```python
import asyncio

from ragu import BuilderArguments, GlobalSearchEngine, KnowledgeGraph, LocalSearchEngine, MixSearchEngine
from ragu.graph.types import CommunitySummary, Entity, Relation
from ragu.models.embedder import EmbedderOpenAI
from ragu.models.llm import LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI


async def main():
    client = CachedAsyncOpenAI(
        base_url="https://api.openai.com/v1",
        api_key="dummy-api-token",
    )
    llm = LLMOpenAI(client=client, model_name="gpt-4o-mini")
    embedder = EmbedderOpenAI(
        client=client,
        model_name="text-embedding-3-small",
        dim=1536,
    )
    graph = KnowledgeGraph(
        llm=llm,
        embedder=embedder,
        builder_settings=BuilderArguments(make_community_summary=False),
    )
    python = Entity("Python", "Language", "A programming language.", ["chunk-1"])
    guido = Entity("Guido van Rossum", "Person", "Creator of Python.", ["chunk-1"])
    relation = Relation(
        subject_id=guido.id,
        object_id=python.id,
        subject_name=guido.entity_name,
        object_name=python.entity_name,
        relation_type="CREATED",
        description="Guido van Rossum created Python.",
        source_chunk_id=["chunk-1"],
    )
    await graph.upsert_entities([python, guido])
    await graph.upsert_relations([relation])
    await graph.upsert_summaries([CommunitySummary(id="com-1", summary="Python has a creator.")])

    local = LocalSearchEngine(llm=llm, knowledge_graph=graph, embedder=embedder)
    global_ = GlobalSearchEngine(llm=llm, knowledge_graph=graph)
    mix = MixSearchEngine(llm=llm, engines=[local, global_])

    response = await mix.query("Summarize the main people and organizations.")
    print(response.response)

    async for event in mix.stream_query("Summarize the main people and organizations."):
        print(event.delta, end="")


asyncio.run(main())
```

### Example 3 - Override a search engine instruction

Every search engine inherits `RaguGenerativeModule`, so `get_prompt` /
`update_prompt` work out of the box:

```python
engine = NaiveSearchEngine(llm=llm, knowledge_graph=graph, embedder=embedder)
engine.get_prompt("naive_search")            # inspect current instruction
engine.update_prompt("naive_search", my_instruction)  # override for this instance only
```

For a full custom-message example see
[`ragu/common/prompts/README.md`](../common/prompts/README.md). Do **not** edit
`DEFAULT_PROMPT_TEMPLATES` directly; `update_prompt` scopes the change to a
single engine instance.

## Integration Points

- LLMs: every `query()` delegates to `batch_query()`; leaf `batch_query()` implementations render one prompt per query and issue a single `llm.batch_chat_completion`. `stream_query()` renders one final-answer prompt and calls `llm.stream_chat_completion`.
- Embedders: local and naive search encode query text through `GraphRetriever`.
- Sparse embedders: local and naive search can issue hybrid dense+sparse vector queries when storage supports sparse vectors.
- Qdrant: hybrid search is handled by vector storage, including Qdrant prefetch/fusion in `QdrantVectorDBStorage`.
- Other modules: search engines read graph artifacts through `KnowledgeGraph.index`.

## Configuration

Shared engine parameters:

- `language`: prompt language, defaulting to `Settings.language`.

Engine token limits are configured centrally via `Settings.llm_context_token_limit`,
`Settings.tokenizer_llm_backend`, and `Settings.tokenizer_llm_name`.

For per-instance control (e.g. several engines with different LLMs / context
windows in the same process), every engine also accepts these constructor
parameters, each defaulting to `None`:

- `max_context_length` (`int | None`) — falls back to `Settings.llm_context_token_limit`.
- `tokenizer_backend` (`Literal["tiktoken", "local"] | None`) — falls back to `Settings.tokenizer_llm_backend`.
- `tokenizer_model` (`str | None`) — falls back to `Settings.tokenizer_llm_name`.

```python
engine = LocalSearchEngine(
    llm=llm, knowledge_graph=kg, embedder=emb,
    max_context_length=16_000,
    tokenizer_model="gpt-4o",
)
```

> Note: an override on `MixSearchEngine` affects **only** its own final-context
> truncation and is **not** propagated to the child engines — each child keeps
> the tokenizer configuration it was constructed with.

Retrieval parameters:

- `top_k`: initial result count for local and naive search.
- `rerank_top_k`: final chunk count for `NaiveSearchEngine` when a reranker is configured.
- `use_summary` and `use_chunks`: toggles for `LocalSearchEngine.query`.
- `allow_partial_failures`: controls `MixSearchEngine` child-engine failures.

## Dependencies

Internal:

- `ragu.graph.KnowledgeGraph`
- `ragu.graph.GraphRetriever`
- `ragu.models`
- `ragu.common.prompts`
- `ragu.utils.token_truncation`

External:

- `jinja2`
- `pydantic`
- `typing_extensions`

## Notes / Pitfalls

- Both global search engines need community summaries. Build with `make_community_summary=True` or call `reindex_community()`.
- `LocalSearchEngine` starts from entity vector search, so it needs entity vectors, not just chunk vectors.
- `NaiveSearchEngine` works with `build_only_vector_context=True`.
- `MixSearchEngine` requires at least one child engine.
- Use `search()` to inspect retrieved context before generating a final answer.
