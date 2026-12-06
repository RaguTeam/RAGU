"""
Adapter over the RAGU engines.
"""

import asyncio
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, TypeVar

from typing_extensions import override

from ragu import (
    CachedAsyncOpenAI,
    EmbedderOpenAI,
    Env,
    GlobalSearchEngine,
    KnowledgeGraph,
    LLMOpenAI,
    LocalSearchEngine,
    MixSearchEngine,
    NaiveSearchEngine,
    Settings,
)
from ragu.api.backends.base import (
    GraphStats,
    SearchStreamEvent,
    RetrieveOutcome,
    SearchBackend,
    SearchCall,
    SearchOutcome,
)
from ragu.api.config import ServiceSettings
from ragu.api.errors import BackendExecutionError, ServiceNotReadyError
from ragu.api.mapping import extract_sources, to_outcome
from ragu.api.models import ChildEngineReport, EngineReport, SearchMode
from ragu.common.logger import logger
from ragu.models.embedder import Embedder
from ragu.models.llm import LLM
from ragu.search_engine.base_engine import (
    BaseEngine,
    ParamsT,
    RetrieveT,
    SearchEngineResponse,
)
from ragu.search_engine.global_search import GlobalSearchParams
from ragu.search_engine.local_search import LocalParams
from ragu.search_engine.mix_search import MixQueryParams
from ragu.search_engine.naive_search import NaiveSearchParams
from ragu.search_engine.query_plan import QueryPlanEngine


_RecordedT = TypeVar("_RecordedT")


class RecordingEngine(BaseEngine[ParamsT, RetrieveT]):
    """
    Child-engine proxy that remembers whether the child actually contributed.

    ``MixSearchEngine`` is constructed with ``allow_partial_failures=True``: a
    child that raises is logged and dropped from the ensemble, so from the
    outside "graph and chunks" is indistinguishable from "chunks only". This
    records the failure on the way past, before the ensemble swallows it.
    """

    def __init__(self, engine: BaseEngine[ParamsT, RetrieveT], mode: SearchMode) -> None:
        self.engine = engine
        # Reuse the child's configuration without initializing another tokenizer.
        self.llm = engine.llm
        self.prompts = engine.prompts
        self.truncation = engine.truncation
        self.mode = mode
        self.error: str | None = None
        self.called = False

    @override
    async def batch_search(self, queries: list[str], params: ParamsT | None = None) -> list[RetrieveT]:
        return await self._record(self.engine.batch_search, queries, params)

    @override
    async def batch_query(self, queries: list[str], params: ParamsT | None = None) -> list[SearchEngineResponse]:
        return await self._record(self.engine.batch_query, queries, params)

    async def _record(
        self,
        call: Callable[[list[str], ParamsT | None], Awaitable[_RecordedT]],
        queries: list[str],
        params: ParamsT | None,
    ) -> _RecordedT:
        self.called = True
        try:
            return await call(queries, params)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            raise

    def report(self) -> ChildEngineReport:
        """
        Describe what this child did, for the response's engine report.
        """
        return ChildEngineReport(
            engine=type(self.engine).__name__,
            mode=self.mode,
            ok=self.called and self.error is None,
            error=self.error,
        )


class RaguBackend(SearchBackend):
    """
    Real backend: a loaded graph plus one engine per search mode.
    """

    def __init__(self, settings: ServiceSettings):
        super().__init__(settings)
        self.graph: KnowledgeGraph | None = None
        self._engines: dict[tuple[SearchMode, str], BaseEngine[Any, Any]] = {}
        self._clients: list[CachedAsyncOpenAI] = []
        self._llm: LLM | None = None
        self._embedder: Embedder | None = None

    async def startup(self) -> None:
        """
        Load the graph and build one engine per search mode.

        :raises ServiceNotReadyError: If credentials, the embedder endpoint or
            the storage folder make the graph unusable.
        """
        settings = self.settings

        self._require_storage_folder(settings.storage_folder)

        if settings.settings_file:
            Settings.load(settings.settings_file)
        Settings.storage_folder = settings.storage_folder
        Settings.language = settings.language

        try:
            env = Env.from_env()
        except Exception as exc:
            raise ServiceNotReadyError(
                "LLM credentials are missing: set LLM_MODEL_NAME, LLM_BASE_URL and LLM_API_KEY "
                f"in the environment or in .env ({exc})."
            ) from exc

        llm_client = CachedAsyncOpenAI(
            base_url=env.llm_base_url,
            api_key=env.llm_api_key,
            rate_min_delay=settings.rate_min_delay,
            rate_max_simultaneous=settings.rate_max_simultaneous,
            cache=settings.llm_cache,
        )
        self._clients.append(llm_client)

        embedder_client = llm_client
        if env.embedder_base_url:
            embedder_client = CachedAsyncOpenAI(
                base_url=env.embedder_base_url,
                api_key=env.embedder_api_key or env.llm_api_key,
            )
            self._clients.append(embedder_client)

        llm = LLMOpenAI(client=llm_client, model_name=env.llm_model_name)
        embedder = EmbedderOpenAI(
            client=embedder_client,
            model_name=env.embedder_model_name or env.llm_model_name,
            dim=settings.embedder_dim,
        )
        if settings.embedder_dim is None:
            try:
                await embedder.initialize()
            except Exception as exc:
                raise ServiceNotReadyError(
                    "Could not detect the embedding dimension: the embedder endpoint is unreachable. "
                    "Set RAGU_API_EMBEDDER_DIM to the dimension the graph was built with, "
                    f"or make the endpoint reachable ({exc})."
                ) from exc

        try:
            # Constructing the graph opens every storage and reads the whole
            # graph file, which takes minutes on a large corpus. Off the event
            # loop, so /health keeps answering while it happens.
            graph = await asyncio.to_thread(
                KnowledgeGraph,
                llm=llm,
                embedder=embedder,
                language=settings.language,
            )
        except Exception as exc:
            raise ServiceNotReadyError(
                f"Failed to load the graph from '{settings.storage_folder}': {exc}"
            ) from exc

        self.graph = graph
        self._llm = llm
        self._embedder = embedder
        # Warm the default language so a misconfigured engine fails at startup
        # rather than on the first request.
        for mode in ("global", "local", "naive"):
            self._leaf_engine(mode, settings.language)
        self._stats = await self._measure(graph)

        if self._stats.is_empty:
            raise ServiceNotReadyError(
                f"The graph at '{settings.storage_folder}' is empty: no entities, chunks or "
                "community summaries. Point RAGU_API_STORAGE_FOLDER at a built graph."
            )

        logger.info(
            "Graph loaded from '{}' (language={}): {}",
            settings.storage_folder,
            settings.language,
            self._stats,
        )

    async def shutdown(self) -> None:
        """
        Close the graph storages and the model clients.

        File-backed storages do nothing here, but server-backed ones (Neo4j,
        remote Qdrant) and the HTTP pool behind every model client stay open
        until closed.
        """
        if self.graph is not None:
            try:
                await self.graph.index.close()
            except Exception:
                logger.exception("Failed to close the graph index")
        for client in self._clients:
            try:
                await client.client.close()
            except Exception:
                logger.exception("Failed to close a model client")
        self._clients.clear()
        self.graph = None
        self._llm = None
        self._embedder = None
        self._engines = {}
        self._stats = None

    @staticmethod
    def _require_storage_folder(storage_folder: str) -> None:
        """
        Reject a storage folder that holds no graph.

        ``Index.__init__`` calls ``Settings.init_storage_folder()``, which
        *creates* the folder when it is missing. Without this check a typo in
        ``RAGU_API_STORAGE_FOLDER`` produces an empty directory and a backend
        that looks healthy while every search comes back empty.

        :param storage_folder: Folder the service was pointed at.
        :raises ServiceNotReadyError: If it is missing, not a directory, or empty.
        """
        if not os.path.isdir(storage_folder):
            raise ServiceNotReadyError(
                f"Storage folder '{storage_folder}' does not exist. Set "
                "RAGU_API_STORAGE_FOLDER to the folder a build run produced; the service "
                "serves a prebuilt graph and never builds one."
            )
        if not os.listdir(storage_folder):
            raise ServiceNotReadyError(
                f"Storage folder '{storage_folder}' is empty. Set RAGU_API_STORAGE_FOLDER "
                "to the folder a build run produced."
            )

    @staticmethod
    async def _measure(graph: KnowledgeGraph) -> GraphStats:
        """
        Count what each search mode has to read.

        Vector-store ids are used rather than materialized entities: the counts
        only decide which modes can run, and listing ids stays cheap on a large
        graph.

        :param graph: The loaded graph.
        :return: Sizes of the stores behind the three search modes.
        """
        index = graph.index
        entities, relations, chunks, summaries = await asyncio.gather(
            index.nodes_vector_db.get_all_ids(),
            index.edges_vector_db.get_all_ids(),
            index.chunks_kv_storage.all_keys(),
            index.community_summary_kv_storage.all_keys(),
        )
        return GraphStats(
            entities=len(entities),
            relations=len(relations),
            chunks=len(chunks),
            community_summaries=len(summaries),
        )

    def _build_engine(self, mode: SearchMode, language: str) -> BaseEngine[Any, Any]:
        """
        Construct one leaf engine for a mode in a language.

        :param mode: ``global``, ``local`` or ``naive``.
        :param language: Answer language baked into the engine.
        :return: The engine.
        """
        graph, llm, embedder = self._require_loaded()
        if mode == "global":
            return GlobalSearchEngine(
                llm=llm, knowledge_graph=graph, language=language
            )
        engine_cls = LocalSearchEngine if mode == "local" else NaiveSearchEngine
        return engine_cls(
            llm=llm, knowledge_graph=graph, embedder=embedder, language=language
        )

    def _leaf_engine(self, mode: SearchMode, language: str) -> BaseEngine[Any, Any]:
        """
        Return a cached leaf engine, building it on first use.

        The engines bake ``language`` in at construction — every engine reads
        ``self.language`` when it renders the answer prompt — so a per-request
        language means a per-language engine. They are cached because with
        ``tokenizer_llm_backend="local"`` the constructor loads a HuggingFace
        tokenizer, which is far too expensive to repeat per request.

        :param mode: Leaf mode to build.
        :param language: Answer language.
        :return: The engine for that pair.
        """
        key = (mode, language)
        engine = self._engines.get(key)
        if engine is None:
            engine = self._build_engine(mode, language)
            # A client picks the language, so the cache is bounded: drop the
            # oldest entry rather than growing without limit.
            while len(self._engines) >= self.settings.engine_cache_size:
                self._engines.pop(next(iter(self._engines)))
            self._engines[key] = engine
        return engine

    def _require_loaded(self) -> tuple[KnowledgeGraph, LLM, Embedder]:
        """
        Return the graph and models built at startup.

        :raises ServiceNotReadyError: If the backend has not started.
        """
        if self.graph is None or self._llm is None or self._embedder is None:
            raise ServiceNotReadyError("Knowledge graph is not loaded yet.")
        return self.graph, self._llm, self._embedder

    def _engine_for(self, call: SearchCall) -> tuple[Any, tuple[RecordingEngine, ...]]:
        """
        Build the engine that answers this call.

        ``mix`` is assembled per request: ``MixSearchEngine`` reads its
        children's parameters from the constructor — ``batch_search`` ignores its
        ``params`` argument and ``batch_query`` reads only ``ensemble_responses``
        — so the ensemble cannot be built once and parameterized later.

        :param call: The resolved request.
        :return: The engine, and the recording proxies of its children if any.
        :raises ServiceNotReadyError: If the graph is not loaded.
        :raises CapabilityUnavailableError: If the graph cannot serve the mode.
        """
        if not self.graph_loaded:
            raise ServiceNotReadyError(
                "Knowledge graph is not loaded yet.", mode=call.mode
            )
        self.require_capability(call.mode)
        language = call.language or self.settings.language

        if call.mode != "mix":
            return self._leaf_engine(call.mode, language), ()

        children = (
            RecordingEngine(self._leaf_engine("local", language), "local"),
            RecordingEngine(self._leaf_engine("naive", language), "naive"),
        )
        engine = MixSearchEngine(
            llm=self._require_llm(),
            engines=list(children),
            engine_params=[
                self.bound_params(call.local_params or LocalParams()),
                self.bound_params(call.naive_params or NaiveSearchParams()),
            ],
            language=language,
        )
        return engine, children

    def _report(
        self,
        call: SearchCall,
        engine_name: str,
        children: tuple[RecordingEngine, ...],
        *,
        query_plan: bool,
    ) -> EngineReport:
        reports = [child.report() for child in children]
        return EngineReport(
            requested=call.mode,
            used=engine_name,
            query_plan=query_plan,
            degraded=any(not report.ok for report in reports),
            children=reports,
        )

    async def stream(self, call: SearchCall) -> AsyncIterator[SearchStreamEvent]:
        engine, children = self._engine_for(call)
        engine_name = type(engine).__name__
        params = self.bound_params(call.params) if call.params is not None else None
        if call.use_query_plan:
            engine = QueryPlanEngine(engine)

        started = False
        try:
            async for event in engine.stream_query(call.query, params):
                if not started:
                    started = True
                    yield SearchStreamEvent(
                        "meta",
                        {
                            "query": call.query,
                            "mode": call.mode,
                            "sources": [
                                source.model_dump()
                                for source in extract_sources(event.retrieval)
                            ],
                            "engines": self._report(
                                call,
                                engine_name,
                                children,
                                query_plan=call.use_query_plan,
                            ).model_dump(),
                        },
                    )
                if event.delta:
                    yield SearchStreamEvent("delta", {"text": event.delta})
        except Exception as exc:
            logger.exception("RAGU {} stream failed", call.mode)
            yield SearchStreamEvent(
                "error",
                {"code": "INTERNAL_ERROR", "message": f"The {call.mode} search engine failed."},
            )
            return

        yield SearchStreamEvent(
            "done",
            {
                "engines": self._report(
                    call, engine_name, children, query_plan=call.use_query_plan
                ).model_dump()
            },
        )

    async def search(self, call: SearchCall) -> list[SearchOutcome]:
        engine, children = self._engine_for(call)
        engine_name = type(engine).__name__
        params = self.bound_params(call.params) if call.params is not None else None

        try:
            if call.use_query_plan:
                engine = QueryPlanEngine(engine)
            responses = await engine.batch_query(list(call.queries), params)
        except Exception as exc:
            logger.exception("RAGU {} search failed", call.mode)
            raise BackendExecutionError(mode=call.mode, detail=str(exc)) from exc

        report = self._report(
            call, engine_name, children, query_plan=call.use_query_plan
        )
        outcomes = []
        for response in responses:
            answer, sources, subqueries = to_outcome(
                response, used_query_plan=call.use_query_plan
            )
            outcomes.append(
                SearchOutcome(
                    answer=answer,
                    sources=sources,
                    subqueries=subqueries,
                    engines=report,
                )
            )
        return outcomes

    async def retrieve(self, call: SearchCall) -> list[RetrieveOutcome]:
        engine, children = self._engine_for(call)
        params = self.bound_params(call.params) if call.params is not None else None

        try:
            # No QueryPlanEngine here: its batch_search delegates straight to the
            # wrapped engine, so wrapping would only imply planning that does not
            # happen.
            retrievals = await engine.batch_search(list(call.queries), params)
        except Exception as exc:
            logger.exception("RAGU {} retrieval failed", call.mode)
            raise BackendExecutionError(mode=call.mode, detail=str(exc)) from exc

        report = self._report(call, type(engine).__name__, children, query_plan=False)
        return [
            RetrieveOutcome(sources=extract_sources(retrieval), engines=report)
            for retrieval in retrievals
        ]

    def _require_llm(self) -> LLM:
        """
        Return the LLM built at startup.

        :raises ServiceNotReadyError: If the backend has not started.
        """
        if self._llm is None:
            raise ServiceNotReadyError("Knowledge graph is not loaded yet.", mode="mix")
        return self._llm
