# RAGU examples

17 notebooks and three Python scripts grouped by topic.
Shared input documents live in `data/`.

| Directory | Topic |
|---|---|
| [graph/](graph/) | Graph construction, configuration, and updates |
| [search/](search/) | Search engines, query planning, and streaming |
| [storage/](storage/) | Graph and vector storage adapters |
| [models/](models/) | LLMs, embedders, rerankers, and prompt customization |
| [preprocessing/](preprocessing/) | Document conversion and Markdown chunking |
| [data/](data/) | Shared English and Russian corpora, PDFs, and Office documents |

## Setup

Install RAGU using the [main installation guide](../README.md#install).
For notebooks, select a Jupyter kernel from an environment with RAGU installed.
You can open them from the repository root, `examples/`, or a topic directory:
examples that use file paths locate the repository root automatically.
Corpora are read from `examples/data/`; persistent indexes and caches are written
to `ragu_working_dir/` in the repository root. Some examples use temporary
directories and remove them when finished.

Most examples need an OpenAI-compatible endpoint:

```bash
export OPENAI_API_KEY=...
export LLM_MODEL_NAME=...
export EMBEDDER_MODEL_NAME=...
export OPENAI_BASE_URL=...  # For example, http://127.0.0.1:8000/v1
```

Start with [graph configuration](graph/knowledge_graph_settings_example.ipynb)
or the [search overview](search/search_engines_example.ipynb).

## Graph construction — `graph/`

| Example | Shows | Needs |
|---|---|---|
| [knowledge_graph_settings_example.ipynb](graph/knowledge_graph_settings_example.ipynb) | `KnowledgeGraph` and `BuilderArguments` options | Keys for graph construction; configuration overview runs without them |
| [incremental_updates_example.ipynb](graph/incremental_updates_example.ipynb) | Updating and deleting data without rebuilding the graph | No API required |
| [batch_operations_example.ipynb](graph/batch_operations_example.ipynb) | Batched model calls, retrieval, and graph operations | Keys |
| [extract_with_llm_and_local_search.py](graph/extract_with_llm_and_local_search.py) | Minimal graph construction and local search workflow | Keys |

```bash
python examples/graph/extract_with_llm_and_local_search.py --lang ru
```

## Search — `search/`

| Example | Shows | Needs |
|---|---|---|
| [search_engines_example.ipynb](search/search_engines_example.ipynb) | Local, global, and naive search over one graph | Keys |
| [mix_search_example.ipynb](search/mix_search_example.ipynb) | Combining contexts and answers with `MixSearchEngine` | Keys |
| [query_plan_example.ipynb](search/query_plan_example.ipynb) | Decomposing a complex question into a subquery graph | Keys |
| [hybrid_local_search_example.ipynb](search/hybrid_local_search_example.ipynb) | Dense + BM25 retrieval and stemmer configuration | Keys; Qdrant uses in-memory storage by default |
| [streaming_example.ipynb](search/streaming_example.ipynb) | Streaming answers from search engines | Keys |
| [batch_retrieval_benchmark.ipynb](search/batch_retrieval_benchmark.ipynb) | Comparing sequential, concurrent, and batched retrieval | No API required |
| [generate_answer.py](search/generate_answer.py) | Interactive search over a prebuilt index with retrieval logging; `--no-llm`, multiple `--engine` values, and `--query-plan` | Prebuilt index and embedder endpoint; LLM for answer generation |

```bash
python examples/search/generate_answer.py --help
```

CLI paths such as `--index` are relative to the current working directory.

## Storage — `storage/`

| Example | Shows | Needs |
|---|---|---|
| [vector_adapters_example.ipynb](storage/vector_adapters_example.ipynb) | NanoVectorDB and Qdrant: dense and hybrid search | Embedder endpoint |
| [graph_adapters_example.ipynb](storage/graph_adapters_example.ipynb) | A shared interface for NetworkX and Neo4j | Main section runs without an API; final section needs a Neo4j server |
| [neo4j_qdrant_setup_example.ipynb](storage/neo4j_qdrant_setup_example.ipynb) | Connecting Neo4j and Qdrant through `StorageArguments` | Keys and both servers |

## Models and prompts — `models/`

| Example | Shows | Needs |
|---|---|---|
| [llm_embedder_reranker_example.ipynb](models/llm_embedder_reranker_example.ipynb) | Direct `LLM`, `Embedder`, and `Scorer` calls, structured output, and streaming | Keys and `RERANKER_MODEL_NAME` |
| [custom_prompts_example.ipynb](models/custom_prompts_example.ipynb) | Prompt registry and instruction customization | Overview runs without an API; keys for graph construction |
| [llm_as_judge_example.ipynb](models/llm_as_judge_example.ipynb) | Evaluating answers with a model without building a graph | Keys |
| [local_embedder_with_short_context.py](models/local_embedder_with_short_context.py) | A local embedder with a short context window | LLM and local embedder endpoints |

```bash
python examples/models/local_embedder_with_short_context.py --lang ru
```

## Document preparation — `preprocessing/`

| Example | Shows | Needs |
|---|---|---|
| [document_convert2md_example.ipynb](preprocessing/document_convert2md_example.ipynb) | Document conversion in the separate [preprocessing environment](../tools/preprocess/README.md), followed by graph construction | uv and a MinerU 4.2.3 server; keys for graph construction |
| [markdown_chunking_example.ipynb](preprocessing/markdown_chunking_example.ipynb) | Splitting Markdown into text, tables, formulas, code, and images | Converted documents; local dependencies for the semantic chunker |

MinerU results are saved to the shared `examples/data/md/result/` directory,
which is also used by the Markdown chunking example.
