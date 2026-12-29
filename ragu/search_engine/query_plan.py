from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Dict, List

from ragu.common.global_parameters import Settings
from ragu.common.prompts.default_models import SubQuery, QueryPlan, RewriteQuery
from ragu.common.prompts.messages import ChatMessages, render
from ragu.common.prompts.prompt_storage import RAGUInstruction, require_prompt_schema
from ragu.search_engine.base_engine import (
    BaseEngine,
    SearchEngineResponse,
    SearchEngineStreamEvent,
    SearchEngineRetrieve,
    EngineParams,
)
from ragu.search_engine.search_functional import _topological_sort
from typing_extensions import override


@dataclass(slots=True)
class QueryPlanRetrieve(SearchEngineRetrieve[Dict[str, SearchEngineResponse]]):
    """Completed subquery answers and their underlying retrieval evidence.

    ``result`` maps subquery ids to their complete child-engine responses.
    Each response retains its own retrieval container and metadata.
    """

    @override
    def to_text(self) -> str:
        """Render all subquery questions and answers for final synthesis."""
        return "\n\n".join(
            f"Subquery {subquery_id}: {answer.query}\nAnswer: {answer}"
            for subquery_id, answer in self.result.items()
        )


class QueryPlanEngine(BaseEngine[EngineParams, SearchEngineRetrieve[Any]]):
    """
    Query planning engine that decomposes complex queries into a DAG of subqueries
    and executes them with an underlying engine.

    Pipeline (batched):
      1. Decompose every input query into a DAG of subqueries in one batched call.
      2. Execute all plans in lockstep by dependency readiness: at each step the
         subqueries that are ready across *all* plans form a single frontier.
      3. The frontier is rewritten (dependency-bearing subqueries only) and
         answered through one batched ``engine.batch_query`` call, so independent
         subqueries — even from different top-level queries — are answered
         together.
      4. Synthesize an answer to every original question from all of its
         completed subqueries, batching final generation across questions.
    """

    def __init__(self, engine: BaseEngine[Any, Any]):
        """
        Initialize a query planner around an existing search engine.

        :param engine: Engine used to answer each planned subquery. Its tokenizer,
            context budget, and output language are reused by the planner.
        """
        prompts = ["query_decomposition", "query_rewrite", "query_plan_synthesis"]
        super().__init__(
            engine.llm,
            prompts=prompts,
            max_context_length=engine.truncation.max_tokens,
            tokenizer_backend=engine.truncation.tokenizer_type,
            tokenizer_model=engine.truncation.model_id,
        )
        self.engine: BaseEngine[Any, Any] = engine
        self.language: str = getattr(engine, "language", Settings.language)

    async def process_queries(self, queries: List[str]) -> List[List[SubQuery]]:
        """
        Decompose a batch of complex queries into subquery DAGs in one LLM call.

        :param queries: Complex natural-language queries to decompose.
        :return: One list of :class:`SubQuery` (a DAG) per input query, aligned
            with ``queries``.
        """
        if not queries:
            return []

        instruction: RAGUInstruction = self.get_prompt("query_decomposition")
        rendered_list: List[ChatMessages] = render(
            instruction.messages,
            query=queries,
        )
        plans: List[QueryPlan] = await self.engine.llm.batch_chat_completion(
            [rendered.to_openai() for rendered in rendered_list],
            output_schema=require_prompt_schema(
                instruction, "query_decomposition", QueryPlan
            ),
            desc="QueryPlan decompose",
        )
        if len(plans) != len(queries):
            raise ValueError("Query decomposition must return one plan per query")
        return [_topological_sort(plan.subqueries) for plan in plans]

    async def process_query(self, query: str) -> List[SubQuery]:
        """
        Decompose a single complex query into a subquery DAG.

        Single-query wrapper around :meth:`process_queries`.

        :param query: Complex natural-language query to decompose.
        :return: List of :class:`SubQuery` objects forming a DAG.
        """
        return (await self.process_queries([query]))[0]

    async def _rewrite_subqueries(
        self,
        subqueries: List[SubQuery],
        contexts: List[Dict[str, SearchEngineResponse]],
    ) -> List[SubQuery]:
        """
        Rewrite a batch of subqueries in one LLM call.

        Each subquery is made self-contained by injecting the answers of the
        dependency subqueries listed in its ``depends_on``.

        :param subqueries: Subqueries to rewrite.
        :param contexts: Per-subquery answer maps (subquery id -> response),
            aligned with ``subqueries``.
        :return: Rewritten subqueries aligned with ``subqueries``.
        """
        if not subqueries:
            return []

        instruction: RAGUInstruction = self.get_prompt("query_rewrite")
        dep_contexts = [
            {k: v for k, v in context.items() if k in subquery.depends_on}
            for subquery, context in zip(subqueries, contexts)
        ]
        rendered_list: List[ChatMessages] = render(
            instruction.messages,
            original_query=[subquery.query for subquery in subqueries],
            context=dep_contexts,
        )
        responses = await self.engine.llm.batch_chat_completion(
            [rendered.to_openai() for rendered in rendered_list],
            output_schema=require_prompt_schema(
                instruction, "query_rewrite", RewriteQuery
            ),
            desc="QueryPlan rewrite",
        )
        if len(responses) != len(subqueries):
            raise ValueError("Query rewriting must return one result per subquery")

        rewritten: List[SubQuery] = []
        for subquery, response in zip(subqueries, responses):
            text = response.query if isinstance(response, RewriteQuery) else response
            rewritten.append(subquery.model_copy(update={"query": text}))
        return rewritten

    async def _rewrite_subquery(
        self,
        subquery: SubQuery,
        context: Dict[str, SearchEngineResponse],
    ) -> SubQuery:
        """
        Rewrite a single subquery using its dependency answers.

        Single-subquery wrapper around :meth:`_rewrite_subqueries`.

        :param subquery: The subquery to rewrite.
        :param context: Mapping of subquery id to prior ``SearchEngineResponse``.
        :return: Copy of ``subquery`` with a rewritten, self-contained query.
        """
        return (await self._rewrite_subqueries([subquery], [context]))[0]

    async def _rewrite_frontier(
        self,
        subqueries: List[SubQuery],
        contexts: List[Dict[str, SearchEngineResponse]],
    ) -> List[SubQuery]:
        """
        Rewrite the dependency-bearing subqueries of a frontier in one batch.

        Subqueries with no dependencies are returned unchanged (their text is
        already self-contained).

        :param subqueries: Frontier subqueries to (possibly) rewrite.
        :param contexts: Per-subquery answer maps, aligned with ``subqueries``.
        :return: Frontier subqueries with dependency-bearing ones rewritten.
        """
        rewritten = list(subqueries)
        indexed = [
            (i, subquery, context)
            for i, (subquery, context) in enumerate(zip(subqueries, contexts))
            if subquery.depends_on
        ]
        if indexed:
            results = await self._rewrite_subqueries(
                [subquery for _, subquery, _ in indexed],
                [context for _, _, context in indexed],
            )
            for (i, _, _), new_subquery in zip(indexed, results):
                rewritten[i] = new_subquery
        return rewritten

    def _render_synthesis(
        self,
        query: str,
        retrieval: QueryPlanRetrieve,
    ) -> ChatMessages:
        """Render an original question with token-limited subquery evidence."""
        instruction = self.get_prompt("query_plan_synthesis")
        return render(
            instruction.messages,
            query=query,
            context=self.truncation(str(retrieval)),
            language=self.language,
        )[0]

    @override
    async def query(self, query: str, params: EngineParams | None = None) -> SearchEngineResponse:
        """
        Execute a complex query using the plan-and-execute pipeline.

        Single-query delegate; the implementation lives in :meth:`batch_query`.

        :param query: The complex natural-language query to answer.
        :param params: Query parameters forwarded to the underlying engine.
        :return: Synthesized answer with a :class:`QueryPlanRetrieve` retaining
            every subquery response. ``payload`` also maps subquery ids to their
            responses for compatibility.
        :raises ValueError: If the plan is empty or its graph is invalid.
        """
        return (await self.batch_query([query], params))[0]

    @override
    async def batch_query(
        self,
        queries: List[str],
        params: EngineParams | None = None,
    ) -> List[SearchEngineResponse]:
        """
        Execute all plans and synthesize answers to the original questions.

        All queries are decomposed in one batched call, then every plan is run in
        lockstep: at each step the subqueries that are ready across all plans are
        rewritten and answered through a single batched ``engine.batch_query``
        call. This merges independent subqueries — including those from different
        top-level queries — into the same child batch.

        :param queries: The complex natural-language queries to answer.
        :param params: Query parameters forwarded to the underlying engine.
        :return: Synthesized ``SearchEngineResponse`` objects aligned with
            ``queries``, each retaining all subquery answers and retrievals.
        :raises ValueError: If any plan is empty, ids are duplicated, or
            dependencies contain a cycle or reference an unknown subquery id.
        """
        if not queries:
            return []

        _, answers = await self._execute_plans(queries, params)
        retrievals = [
            QueryPlanRetrieve(query=query, result=dict(plan_answers))
            for query, plan_answers in zip(queries, answers)
        ]
        instruction = self.get_prompt("query_plan_synthesis")
        responses = await self.llm.batch_chat_completion(
            [self._render_synthesis(query, retrieval).to_openai()
             for query, retrieval in zip(queries, retrievals)],
            output_schema=instruction.pydantic_model,
            desc="QueryPlan synthesize",
        )
        if len(responses) != len(queries):
            raise ValueError("Query synthesis must return one answer per query")
        return [
            SearchEngineResponse(
                query=query,
                response=response,
                retrieval=retrieval,
                payload=dict(retrieval.result),
            )
            for query, response, retrieval in zip(queries, responses, retrievals)
        ]

    async def _execute_plans(
        self,
        queries: List[str],
        params: EngineParams | None,
    ) -> tuple[List[List[SubQuery]], List[Dict[str, SearchEngineResponse]]]:
        """Validate every plan before executing shared dependency frontiers."""
        plans = [_topological_sort(plan) for plan in await self.process_queries(queries)]
        if len(plans) != len(queries):
            raise ValueError("Query decomposition must return one plan per query")

        answers: List[Dict[str, SearchEngineResponse]] = [{} for _ in plans]
        pending: List[List[SubQuery]] = [list(plan) for plan in plans]

        while any(pending):
            frontier_plan_idx: List[int] = []
            frontier: List[SubQuery] = []
            for plan_idx, plan_pending in enumerate(pending):
                for subquery in plan_pending:
                    if all(dep in answers[plan_idx] for dep in subquery.depends_on):
                        frontier_plan_idx.append(plan_idx)
                        frontier.append(subquery)

            if not frontier:
                raise ValueError("Query plan dependencies contain a cycle or an unknown id")

            rewritten = await self._rewrite_frontier(
                frontier,
                [answers[plan_idx] for plan_idx in frontier_plan_idx],
            )

            responses = await self.engine.batch_query(
                [subquery.query for subquery in rewritten],
                params,
            )
            if len(responses) != len(frontier):
                raise ValueError("Child engine must return one answer per subquery")

            for plan_idx, subquery, response in zip(frontier_plan_idx, frontier, responses):
                answers[plan_idx][subquery.id] = response

            for plan_idx in set(frontier_plan_idx):
                resolved = answers[plan_idx]
                pending[plan_idx] = [sq for sq in pending[plan_idx] if sq.id not in resolved]

        return plans, answers

    @override
    async def stream_query(
        self,
        query: str,
        params: EngineParams | None = None,
    ) -> AsyncIterator[SearchEngineStreamEvent]:
        """
        Execute all subqueries and stream synthesis of the original question.

        All subqueries are executed normally so their complete answers can be
        used for rewriting and synthesis. Final generation uses the shared LLM's
        ``stream_chat_completion`` method and the same prompt as ``batch_query``.

        :param query: The complex natural-language query to answer.
        :param params: Query parameters forwarded to the underlying engine.
        :returns: Async iterator of final-answer text deltas.
        :raises ValueError: If the plan is empty, ids are duplicated, or
            dependencies contain a cycle or reference an unknown subquery id.
        """
        plans, answers = await self._execute_plans([query], params)
        retrieval = QueryPlanRetrieve(query=query, result=dict(answers[0]))
        conversation = self._render_synthesis(query, retrieval).to_openai()
        payload = {"answers": dict(answers[0]), "plan": plans[0]}
        async for delta in self.llm.stream_chat_completion(conversation):
            yield SearchEngineStreamEvent(
                query=query,
                retrieval=retrieval,
                delta=delta,
                payload=payload,
            )

    @override
    async def search(self, query: str, params: EngineParams | None = None) -> SearchEngineRetrieve:
        """
        Delegate search directly to the underlying engine.

        :param query: The search query.
        :param params: Retrieval parameters passed to the underlying engine.
        :return: Retrieval container returned by the underlying engine.
        """
        return await self.engine.search(query, params)

    @override
    async def batch_search(
        self,
        queries: List[str],
        params: EngineParams | None = None,
    ) -> List[SearchEngineRetrieve]:
        """
        Delegate batched search directly to the underlying engine.

        Query planning does not apply to retrieval-only calls, so this forwards
        the whole batch to the child engine's ``batch_search``.

        :param queries: Input query strings.
        :param params: Retrieval parameters passed to the underlying engine.
        :return: Retrieval containers aligned with ``queries``.
        """
        return await self.engine.batch_search(queries, params)
