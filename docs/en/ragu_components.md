# RAGU

---

1. [Terminology](#terminology)
2. [Introduction to the Knowledge Graph Construction Methodology](#introduction-to-the-knowledge-graph-construction-methodology)

   1. [Text Chunking](#1-text-chunking)
   2. [Entity, Relation, and Description Extraction](#2-entity-relation-and-description-extraction)
   3. [Triplet Processing](#3-triplet-processing)
   4. [Graph Construction and Community Detection](#4-graph-construction-and-community-detection)
3. [RAG](#rag)

   1. [Local Search](#local-search)
   2. [Global Search](#global-search)
4. [RAGU Components](#ragu-components)

   1. [Chunkers](#chunkers)
   2. [Graph Extraction Pipeline](#graph-extraction-pipeline)
   3. [Knowledge Graph](#knowledge-graph)
   4. [Knowledge Graph Search](#knowledge-graph-search)

---

## Terminology

1. **Chunk** — a fragment of text obtained by splitting the original corpus into smaller parts.
2. **Chunking** — the process of dividing text into fragments (chunks).
3. **Entity (node/vertex)** — an object extracted from text that has independent meaning (e.g., a person, organization, event, or location). In a graph, it is represented as a vertex.
4. **Relation (edge/link)** — a semantic connection between two entities (e.g., *“Peter I — ruler → Russian Empire”*). In a graph, it is represented as an edge.
5. **Community** — a subgroup of vertices that are densely interconnected internally but weakly connected to the rest of the graph (cluster/community).
6. **Summarization** — the process of generating a concise, unified representation of a text or a set of descriptions.
7. **Abstractive question** — a question that requires aggregating and connecting information from across the entire corpus (e.g., “What was each podcast speaker’s opinion on using AI in medicine?”).
8. **Extractive question** — a question that can be answered by locating a specific fragment in the text (e.g., “In what year was Peter I born?”).

---

## Introduction to the Knowledge Graph Construction Methodology

### Document preparation

Convert PDFs, images and Office documents before graph construction with the
standalone [MinerU preprocessing tool](../../tools/preprocess/README.md).
It has its own Python 3.11+ environment and a locked MinerU version. The RAGU
package supports Python 3.10+ and does not install MinerU. Its Markdown chunkers
and `Document.from_mineru(folder)` read the generated files without the SDK.

### 1. Text Chunking

To make processing more efficient, the input text corpus is divided into small fragments.
RAGU supports several chunking strategies:

* **`SimpleChunker`** — fixed-length splitting by text size.
* **`SemanticTextChunker`** — chunking that preserves semantic coherence between sentences.
* **`SmartSemanticChunker`** — an advanced semantic chunking approach based on `smart_chunker`.

---

### 2. Entity, Relation, and Description Extraction

For each text fragment, structured information is extracted:

* **Entities** — textual representation, entity type, and contextual description.
* **Relations** — description of the semantic link between two entities (or a relation class), and its confidence score.

> **RAGU uses entity and relation classes from [NEREL](https://github.com/nerel-ds/NEREL).**
>
> `Entity` and `Relation` are base graph model classes. They can be inherited for domain-specific nodes and edges as long as storage adapters can still operate on the `Node` / `Edge` base contracts.

In the standard extraction pipeline, NEREL entity and relation types are injected into extraction prompts by default. You can pass custom `entity_types` and `relation_types` to the LLM extractors when you need a different ontology.

> The full list of entity and relation types is in [`ontology.md`](ontology.md).

---

### 3. `Triplet` Processing

Due to text diversity and parallel extraction, duplicate entities and relations may appear.
To unify them, RAGU performs aggregation and summarization:

1. All descriptions of the same entity or relation are aggregated.
2. Optionally, aggregated texts are summarized by an LLM to produce a single, consistent description.

**Example:**

* Input:
 *Пётр Первый* → "русский царь"
 * *Пётр Великий* → "реформатор"
* Summarized:
  * *Пётр I (Пётр Великий)* → "Император России, проводивший масштабные реформы"

Responsible components:

* **`EntitySummarizer`** — aggregation and summarization of entity descriptions.
* **`RelationSummarizer`** — aggregation and summarization of relations.

> **TODO:** ontology-based entity alignment that merges different surface forms of the same entity (e.g., *“Peter I”*, *“Emperor Peter the Great”*).
> See [Chepurova A. et al., 2024](https://aclanthology.org/2024.textgraphs-1.5.pdf).

---

### 4. Graph Construction and Community Detection

After entity and relation extraction, all elements are merged into a unified graph.
The persisted graph is a directed multigraph: relations preserve source entity, target entity, and relation identity. Community detection builds an undirected projection internally for clustering.

To enable **abstractive question answering**, RAGU follows the **GraphRAG methodology**, where the graph is clustered into **communities** and summarized.
Community detection is performed using the [Leiden algorithm](https://en.wikipedia.org/wiki/Leiden_algorithm).

Each community summary has the following structure:

```json
{
    "title": "<report_title>",
    "summary": "<brief_description>",
    "rating": "<importance_score>",
    "rating_explanation": "<rationale_for_rating>",
    "findings": [
        {
            "summary": "<short finding description>",
            "explanation": "<detailed explanation>"
        },
        {
            "summary": "<short finding description>",
            "explanation": "<detailed explanation>"
        }
    ]
}
```

Community summarization is handled by the instruction `community_report`.
During query processing, these summaries are transformed into textual context for the LLM.

---

## RAG

### Local Search

Local search is best suited for **fine-grained, extractive queries**—the “needle-in-a-haystack” type of problem (e.g., “When did Alexander II die?”).

Workflow:

1. Retrieve relevant entities for the query.
2. Collect all related relations and neighboring entities.
3. Collect relevant community summaries.
4. Retrieve original chunks where those entities appeared.

Entity relevance is determined by the cosine similarity between query embeddings and entity embeddings.

**Context structure example:**

```markdown
**Сущности**
Сущность, тип сущности, описание сущности
...

**Отношения**
Сущность-источник, целевая сущность, описание отношения, ранг отношения
...

**Саммари**
...

**Тексты**
...
```

The query and the gathered context are then passed to the LLM to produce the final answer.
Handled by the instruction `local_search`.

---

### Global Search

Global search operates at the **community level**:

1. Get all communities.
2. Generate a **meta-answer** for each community, each with a relevance rating between 0 and 10.
3. Sort meta-answers by relevance and use them as higher-level context for the LLM to produce a global response.

**Meta-answer structure:**

```json
{
    "reasoning": "<explanation of context relevance>",
    "response": "<generated answer>",
    "rating": "<relevance score>"
}
```

Meta-answer generation is controlled by `global_search_context`, and final synthesis by `global_search`.
Note: Global search is a **computationally expensive** operation.

---

## RAGU Components

### Chunkers

Markdown chunkers split text at object boundaries to preserve source order. Local image attachments must resolve inside the document folder; paths outside it raise `ValueError`. See the [chunker documentation](../../ragu/chunker/README.md#markdownchunker-recursivemarkdownchunker-semanticmarkdownchunker).

The first step in graph construction is splitting raw text corpora into chunks.
RAGU implements several chunking strategies and supports user-defined ones.

The chunker interface is defined in `BaseChunker` (`ragu/chunker/base_chunker.py`).

RAGU has a naive chunker and semantic chunkers:

* **`SimpleChunker`** — fixed-size text splitting.
* **`SemanticTextChunker`** — sentence-aware semantic splitting.
* **`SmartSemanticChunker`** — semantic splitting backed by `smart_chunker`.

The advanced semantic chunker is implemented as `SmartSemanticChunker`.
See details at: [smart_chunker GitHub](https://github.com/bond005/smart_chunker/tree/main).

---

### Graph Extraction Pipeline

RAGU supports two extraction strategies:

1. Single-step LLM extraction with `ArtifactsExtractorLLM`.
2. Two-stage LLM extraction with `TwoStageArtifactsExtractorLLM`.

#### ArtifactsExtractorLLM

`ArtifactsExtractorLLM` implements the standard GraphRAG method for entity and relation extraction via LLMs.

```python
from ragu.models.llm import LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI
from ragu.triplet import ArtifactsExtractorLLM, TwoStageArtifactsExtractorLLM

client = CachedAsyncOpenAI(
    base_url="https://api.openai.com/v1",
    api_key="dummy-api-token",
    rate_max_simultaneous=10,
    rate_max_per_minute=100,
)
llm = LLMOpenAI(
    client=client,
    model_name="gpt-4o-mini",
)

single_step_extractor = ArtifactsExtractorLLM(
    llm=llm,
    do_validation=True,
)

two_stage_extractor = TwoStageArtifactsExtractorLLM(
    llm=llm,
    do_entity_validation=True,
    do_relation_validation=True,
)
```

To enable response caching for every client without repeating `cache=...`, set `Settings.cache_path` once (see `ragu/models/README.md` and `ragu/common/README.md`). The path must be a stable directory **independent of `Settings.storage_folder`** (which is per-run); mind stale hits when changing model, temperature, or provider.

Single-step extraction and validation are driven by the `artifact_extraction` and `artifact_validation` prompts. Two-stage extraction uses `entity_extraction`, `entity_validation`, `relation_extraction`, and `relation_validation`.

---

### Knowledge Graph

For efficient retrieval, all graph elements are indexed and stored.
The main abstraction for managing this data is the `KnowledgeGraph` class.

```python
from ragu import BuilderArguments, KnowledgeGraph, SimpleChunker
from ragu.models.embedder import EmbedderOpenAI
from ragu.models.llm import LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI
from ragu.triplet import TwoStageArtifactsExtractorLLM

# Shared client — works for small-to-medium corpora
client = CachedAsyncOpenAI(
    base_url="https://api.openai.com/v1",
    api_key="dummy-api-token",
    rate_max_simultaneous=10,
    rate_max_per_minute=100,
)

# For large corpora (thousands of entities), use separate clients:
#
# llm_client = CachedAsyncOpenAI(
#     base_url="https://api.openai.com/v1",
#     api_key="dummy-api-token",
#     rate_max_simultaneous=5,
#     rate_max_per_minute=60,
# )
# embed_client = CachedAsyncOpenAI(
#     base_url="https://api.openai.com/v1",
#     api_key="dummy-api-token",
#     rate_max_simultaneous=20,
#     rate_max_per_minute=500,
#     timeout=60.0,
# )

llm = LLMOpenAI(
   client=client,
   model_name="gpt-4o-mini"
)
embedder = EmbedderOpenAI(
    client=client,
    model_name="text-embedding-3-large",
    dim=3072,
)

chunker = SimpleChunker(max_chunk_size=1000)
artifact_extractor = TwoStageArtifactsExtractorLLM(llm=llm)
builder_settings = BuilderArguments(
    use_llm_summarization=True,
    use_clustering=True,
    cluster_only_if_more_than=2,
    make_community_summary=True,
)

knowledge_graph = KnowledgeGraph(
    llm=llm,
    embedder=embedder,
    chunker=chunker,
    artifact_extractor=artifact_extractor,
    builder_settings=builder_settings,
    language="russian",
)

await knowledge_graph.build_from_docs(["Text document to index."])
```

Each entity, relation, community summary, and source chunk is stored through the configured storage adapters. Dense vectors are produced by `embedder`; optional sparse vectors are produced by `sparse_embedder` and used for hybrid search.

---

### Knowledge Graph Search

#### Local Search

Local search acts as a **granular vector-based RAG**.
It retrieves top-k relevant entities, then expands their neighborhoods:

1. All neighboring entities
2. All relations involving them
3. Their community summaries
4. The original chunks from which they were extracted

This structured context is used to answer the user’s query.

```python
from ragu.search_engine import LocalSearchEngine

local_search = LocalSearchEngine(
    llm=llm,                         # LLM for the final answer
    knowledge_graph=knowledge_graph, # Knowledge graph
    embedder=embedder,               # Embedder for query vectorization
)

search_result = await local_search.a_search("Who wrote the novel 'Quo Vadis'?")
result = await local_search.a_query("Who wrote the novel 'Quo Vadis'?")
print(result.response)
```

#### Global Search

Global search operates on community summaries:

1. Get all communities.
2. Generate a **meta-answer** for each community, each with a relevance rating between 0 and 10.
3. Sort meta-answers by relevance and use them as higher-level context for the LLM to produce a global response.


```python
from ragu.search_engine import GlobalSearchEngine

global_search = GlobalSearchEngine(
    llm=llm,
    knowledge_graph=knowledge_graph,
)

search_result = await global_search.a_search("Who wrote the novel 'Quo Vadis'?")
result = await global_search.a_query("Who wrote the novel 'Quo Vadis'?")
print(result.response)
```

#### Naive Search

Naive search is vector RAG over source chunks. It does not expand through graph neighborhoods; it retrieves relevant chunks from vector storage and uses them as context for the LLM.

```python
from ragu.search_engine import NaiveSearchEngine

naive_search = NaiveSearchEngine(
    llm=llm,
    knowledge_graph=knowledge_graph,
    embedder=embedder,
)

search_result = await naive_search.a_search("Who wrote the novel 'Quo Vadis'?")
result = await naive_search.a_query("Who wrote the novel 'Quo Vadis'?")
print(result.response)
```

#### Mix Search

Mix search runs several search engines and asks the LLM to synthesize a final answer from their responses. It is useful when you want graph neighborhood context, chunk-level vector context, and community-summary context in one answer.

```python
from ragu.search_engine import MixSearchEngine

mix_search = MixSearchEngine(
    llm=llm,
    engines=[local_search, naive_search, global_search],
)

result = await mix_search.a_query("Who wrote the novel 'Quo Vadis'?")
print(result.response)
```

#### Query Planning

`QueryPlanEngine` wraps any search engine and decomposes complex questions into dependent subqueries before producing the final answer.

After executing all subqueries, it synthesizes an answer to the **original
question** from the intermediate answers, including independent branches.
`stream_query()` streams this final synthesis after the complete plan has run.
Empty plans, duplicate IDs, unknown dependencies, and cycles raise `ValueError`
before any subquery executes. The wrapper inherits the child engine's tokenizer
and context budget. See the [query engine reference](../../ragu/search_engine/README.md#queryplanengine)
for the combined retrieval container, streaming metadata, and synthesis prompt.

```python
from ragu.search_engine import QueryPlanEngine

planned_search = QueryPlanEngine(local_search)

result = await planned_search.a_query(
    "Who wrote the novel 'Quo Vadis' and what country was the author from?"
)
print(result.response)
```

Example of a decomposed query:

```python
subqueries = await planned_search.process_query(
    "Who wrote the novel 'Quo Vadis' and what country was the author from?"
)

for subquery in subqueries:
    print(subquery.id, subquery.query, subquery.depends_on)

# Possible output:
# q1 Who wrote the novel 'Quo Vadis'? []
# q2 What country was the author from? ['q1']
```

### Decision Model

A decision model answers a closed question with a single output token and reads
the answer distribution from that token's `top_logprobs`. It is a cheap way to
select relevant graph edges, chunks or communities, or to route a query, without
parsing generated text. It can reuse the answering `LLM` or use a separate one
(for example a local vLLM model for decisions and an API model for answers).

```python
from ragu import DecisionModel

decision_model = DecisionModel(llm)

output = await decision_model.a_score_pointwise(
    query="Who wrote the novel 'Quo Vadis'?",
    candidates=chunks,
    format_fn=lambda chunk: chunk.content,
)
print([candidate.probability for candidate in output.scored])
```

Methods, parameters and backend notes (OpenAI `logit_bias`, vLLM
`allowed_token_ids`) are documented in
[`../../ragu/decision/README.md`](../../ragu/decision/README.md).

`DecisionSearchEngine` uses a decision model to choose the context. It starts from
the same neighbourhood as `LocalSearchEngine`, then the model judges the entities,
relations and chunks most similar to the query, and only what it keeps goes into
the answer prompt. `DecisionParams(select_hops=2)` adds a second hop: the relations
kept on the first hop lead to new entities, whose relations and chunks are judged
with the facts found so far in the prompt. This helps on multi-hop questions, where
the facts needed for the answer are not in the immediate neighbourhood of the
retrieved entities, and makes the context much shorter, but costs one request per
candidate. `LocalSearchEngine` makes no decision-model calls. Options and
diagnostics are listed in
[`../../ragu/search_engine/README.md`](../../ragu/search_engine/README.md).

The `best_first` policy does not require a relation to pass a threshold: each round
expands the relations with the highest P(Y) until the `max_decisions` budget (150 by
default) runs out. With `next_query="subquestion"` the LLM writes the next question and
the whole index is searched for it. The context is filled with the most probable
candidates within `max_context_tokens`. All options:
[`../../ragu/search_engine/README.md`](../../ragu/search_engine/README.md).

---

### Prompt Tuning

Every LLM-powered component in RAGU inherits `RaguGenerativeModule` and allows
you to inspect and override instructions. Instructions are defined by the
`RAGUInstruction` class, which binds a Jinja2-templated conversation
(`messages: ChatMessages`) with an optional Pydantic schema (`pydantic_model`),
a short `description`, and an optional `few_shot_formatter`.

Retrieve the instructions used by a component:

```python
from ragu import LocalSearchEngine

search_engine = LocalSearchEngine(
    llm=llm,
    knowledge_graph=knowledge_graph,
    embedder=embedder,
)

all_prompts = search_engine.get_prompts()             # name -> RAGUInstruction
local_search_prompt = search_engine.get_prompt("local_search")
print(local_search_prompt.messages.to_str())
```

Override an instruction with `search_engine.update_prompt(name, instruction)`.
Do **not** edit `DEFAULT_PROMPT_TEMPLATES` directly — `update_prompt` scopes the
change to a single instance. Full field reference, custom-message examples, and
few-shot formatting are in
[`../../ragu/common/prompts/README.md`](../../ragu/common/prompts/README.md).
```

Tables and formulas from Markdown chunkers become ordinary `Entity` nodes with
`TABLE` / `FORMULA` types. A separate linking stage uses surrounding text and its
already extracted subgraph; it does not extract entities inside the objects.
Chunk `to_embed()` supplies dense/sparse vectors and reranking, while `to_llm()`
supplies extraction and answer context. Local search includes chunks of connected
object nodes. See [configuration and example](../../ragu/graph/README.md#table-and-formula-metanodes).

Document hashes are checked before invoking the chunker, so repeated ingestion
skips both chunking and description generation. Completion hashes are persisted
after the build succeeds and invalidated when their source chunks are deleted.
Chunk-ID deduplication remains a separate step. See the
[document registry details](../../ragu/graph/README.md#table-and-formula-metanodes).

The nearby linking stage reuses `RelationsExtractionModel`: endpoint names are
resolved to known nodes, and relation strength is retained. Relation sources
contain the object chunk and the supplied neighboring text window; they do not
represent individual citations selected by the model.

Table and formula linking now use separate `table_relations` and
`formula_relations` instructions and separate request batches. Jinja2 user
templates render chunks before and after the object as plain text blocks,
without JSON serialization.
Both retain `RelationsExtractionModel`. See the
[prompt constants and template parameters](../../ragu/common/prompts/README.md#table-and-formula-relation-prompts).


### Typed decisions

Typed decisions about one state are available through the `DecisionClient` protocol, implemented by `CachedAsyncOpenAI` (OpenAI) and `TypeSafeClient` (TypeSafe/OpenRouter Jev). Questions can combine predicates, choices and ordered score rubrics. See the [model layer reference](../../ragu/models/README.md#decisions-typed-questions-about-one-state) for the canonical usage example, configuration and error semantics.
