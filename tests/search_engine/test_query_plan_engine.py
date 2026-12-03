from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock

import pytest

from ragu import QueryPlanRetrieve
from ragu.common.global_parameters import Settings
from ragu.common.prompts.default_models import QueryPlan, RewriteQuery, SubQuery
from ragu.search_engine.base_engine import (
    BaseEngine,
    EngineParams,
    SearchEngineResponse,
    SearchEngineRetrieve,
)
from ragu.search_engine.query_plan import QueryPlanEngine
from ragu.search_engine.search_functional import _topological_sort


@dataclass(slots=True)
class _Retrieve(SearchEngineRetrieve[str]):
    def to_text(self) -> str:
        return self.result


class _ScriptedLLM:
    def __init__(self, plans: list[list[SubQuery]]):
        self.plans = plans
        self.calls: list[tuple[list, type]] = []
        self.streams: list[list] = []

    async def batch_chat_completion(
        self, conversations: list, output_schema: type = str, **kwargs: Any,
    ) -> list:
        self.calls.append((conversations, output_schema))
        if output_schema is QueryPlan:
            return [QueryPlan(subqueries=plan) for plan in self.plans]
        if output_schema is RewriteQuery:
            return [
                RewriteQuery(query="resolved " + conversation[0]["content"]
                             .partition("Original subquery:\n")[2]
                             .partition("\n\nDependency answers:")[0].strip())
                for conversation in conversations
            ]
        return ["Complete answer" for _ in conversations]

    async def stream_chat_completion(
        self, conversation: list, **kwargs: Any,
    ) -> AsyncIterator[str]:
        self.streams.append(conversation)
        yield "Complete "
        yield "answer"


class _ChildEngine(BaseEngine):
    def __init__(self, llm: _ScriptedLLM, max_context_length: int = 30000):
        super().__init__(
            llm=llm,
            prompts=[],
            tokenizer_backend="tiktoken",
            tokenizer_model="gpt-4o",
            max_context_length=max_context_length,
        )
        self.language = "russian"
        self.calls: list[tuple[list[str], EngineParams | None]] = []

    async def batch_query(
        self, queries: list[str], params: EngineParams | None = None,
    ) -> list[SearchEngineResponse]:
        self.calls.append((list(queries), params))
        return [
            SearchEngineResponse(
                query=query,
                response=f"Evidence for {query}",
                retrieval=_Retrieve(query=query, result=f"Sources for {query}"),
                payload={"child_metadata": True},
            )
            for query in queries
        ]

    async def batch_search(
        self, queries: list[str], params: EngineParams | None = None,
    ) -> list[_Retrieve]:
        return [_Retrieve(query=query, result=f"Sources for {query}") for query in queries]


def _sq(id: str, query: str, *dependencies: str) -> SubQuery:
    return SubQuery(id=id, query=query, depends_on=list(dependencies))


def _planner(plans: list[list[SubQuery]], **kwargs: Any) -> QueryPlanEngine:
    return QueryPlanEngine(_ChildEngine(_ScriptedLLM(plans), **kwargs))


def _conversations(planner: QueryPlanEngine, schema: type) -> list:
    return [conversations for conversations, model in planner.llm.calls if model is schema]


async def test_independent_answers_are_synthesized_for_original_question():
    planner = _planner([[_sq("q1", "country A"), _sq("q2", "country B")]])
    response = await planner.query("Compare country A and country B")

    assert response.query == "Compare country A and country B"
    assert response.response == "Complete answer"
    prompt = _conversations(planner, str)[0][0][0]["content"]
    assert response.query in prompt
    assert "Evidence for country A" in prompt
    assert "Evidence for country B" in prompt
    assert "russian" in prompt
    assert isinstance(response.retrieval, QueryPlanRetrieve)
    assert set(response.retrieval.result) == {"q1", "q2"}
    assert response.retrieval.result["q1"].retrieval.to_text() == "Sources for country A"
    assert response.retrieval.result["q2"].payload == {"child_metadata": True}
    assert response.payload == response.retrieval.result


async def test_batch_frontiers_rewrites_and_synthesis_are_isolated_per_plan():
    planner = _planner([
        [_sq("q2", "final A", "q1"), _sq("q1", "source A")],
        [_sq("q1", "source B"), _sq("q2", "final B", "q1")],
    ])
    params = EngineParams()
    responses = await planner.batch_query(["original A", "original B"], params)

    assert planner.engine.calls == [
        (["source A", "source B"], params),
        (["resolved final A", "resolved final B"], params),
    ]
    assert [response.query for response in responses] == ["original A", "original B"]
    rewrite_prompts = _conversations(planner, RewriteQuery)[0]
    assert "Evidence for source A" in rewrite_prompts[0][0]["content"]
    assert "Evidence for source B" not in rewrite_prompts[0][0]["content"]
    assert "Evidence for source B" in rewrite_prompts[1][0]["content"]
    assert "Evidence for source A" not in rewrite_prompts[1][0]["content"]
    synthesis = _conversations(planner, str)
    assert len(synthesis) == 1
    assert len(synthesis[0]) == 2
    assert "original A" in synthesis[0][0][0]["content"]
    assert "Evidence for resolved final A" in synthesis[0][0][0]["content"]
    assert "Evidence for source B" not in synthesis[0][0][0]["content"]
    assert "original B" in synthesis[0][1][0]["content"]
    assert "Evidence for source A" not in synthesis[0][1][0]["content"]


async def test_stream_synthesizes_all_answers_without_child_stream_support():
    planner = _planner([[
        _sq("q1", "author"), _sq("q2", "country", "q1"), _sq("q3", "other fact"),
    ]])
    response = await planner.query("Who was the author, where were they from, and another fact?")
    events = [event async for event in planner.stream_query(response.query)]

    assert "".join(event.delta for event in events) == response.response
    assert planner.llm.streams == [_conversations(planner, str)[0][0]]
    assert planner.engine.calls == 2 * [
        (["author", "other fact"], None), (["resolved country"], None),
    ]
    for event in events:
        assert event.query == response.query
        assert set(event.retrieval.result) == {"q1", "q2", "q3"}
        assert event.payload["answers"] == event.retrieval.result
        assert {subquery.id for subquery in event.payload["plan"]} == {"q1", "q2", "q3"}


_INVALID_PLANS = [
    pytest.param([], id="empty"),
    pytest.param([_sq("q1", "source"), _sq("q1", "dependent", "q1")], id="duplicate-id"),
    pytest.param([_sq("q1", "source", "unknown")], id="unknown-dependency"),
    pytest.param([_sq("q1", "source", "q1")], id="self-cycle"),
    pytest.param([_sq("q1", "one", "q2"), _sq("q2", "two", "q1")], id="cycle"),
]


@pytest.mark.parametrize("plan", _INVALID_PLANS)
def test_query_plan_schema_rejects_invalid_graphs(plan):
    with pytest.raises(ValueError):
        QueryPlan(subqueries=plan)


@pytest.mark.parametrize("plan", _INVALID_PLANS)
@pytest.mark.parametrize("stream", [False, True], ids=["batch", "stream"])
async def test_execution_revalidates_plan_before_any_child_calls(plan, stream):
    planner = _planner([plan])
    # Custom decomposition implementations must obey the same validation rules.
    planner.process_queries = AsyncMock(return_value=[plan])
    with pytest.raises(ValueError):
        if stream:
            _ = [event async for event in planner.stream_query("original")]
        else:
            await planner.query("original")
    assert planner.engine.calls == []
    assert planner.llm.calls == []
    assert planner.llm.streams == []


async def test_entire_batch_is_validated_before_executing_valid_roots():
    planner = _planner([])
    planner.process_queries = AsyncMock(return_value=[
        [_sq("q1", "valid plan")],
        [_sq("q1", "valid root"), _sq("q2", "broken", "missing")],
    ])
    with pytest.raises(ValueError, match="unknown"):
        await planner.batch_query(["first", "second"])
    assert planner.engine.calls == []


async def test_empty_batch_does_not_call_llm_or_child():
    planner = _planner([])
    assert await planner.batch_query([]) == []
    assert await planner.process_queries([]) == []
    assert planner.llm.calls == []
    assert planner.engine.calls == []


def test_wrapper_inherits_explicit_child_tokenizer_instead_of_global_defaults(monkeypatch):
    monkeypatch.setattr(Settings, "tokenizer_llm_backend", "local")
    monkeypatch.setattr(Settings, "tokenizer_llm_name", "unsupported-global-model")
    monkeypatch.setattr(Settings, "llm_context_token_limit", 9999)
    planner = _planner([[_sq("q1", "question")]], max_context_length=73)
    assert planner.truncation.tokenizer_type == "tiktoken"
    assert planner.truncation.model_id == "gpt-4o"
    assert planner.truncation.max_tokens == 73


async def test_synthesis_limits_evidence_but_retains_complete_retrieval():
    source = "long source " * 100
    planner = _planner([[_sq("q1", source)]], max_context_length=16)
    response = await planner.query("original question")
    prompt = _conversations(planner, str)[0][0][0]["content"]
    context = prompt.partition("Completed subqueries:\n")[2].strip()
    assert len(planner.truncation.encoder.encode(context)) <= 16
    assert response.query in prompt
    assert response.retrieval.result["q1"].response == f"Evidence for {source}"
    assert len(planner.truncation.encoder.encode(str(response.retrieval))) > 16


async def test_search_only_delegates_to_child_without_planning():
    planner = _planner([])
    expected = _Retrieve(query="question", result="context")
    planner.engine.batch_search = AsyncMock(return_value=[expected])
    params = EngineParams()
    assert await planner.search("question", params) is expected
    planner.engine.batch_search.assert_awaited_once_with(["question"], params)
    assert planner.llm.calls == []


async def test_misaligned_child_results_raise_instead_of_retrying_forever():
    planner = _planner([[_sq("q1", "question")]])
    planner.engine.batch_query = AsyncMock(return_value=[])
    with pytest.raises(ValueError, match="Child engine"):
        await planner.query("original")
    planner.engine.batch_query.assert_awaited_once()


def test_topological_sort_handles_a_deep_out_of_order_plan():
    plan = [_sq("q0", "root")] + [
        _sq(f"q{i}", f"question {i}", f"q{i - 1}") for i in range(1, 1500)
    ]
    ordered = _topological_sort(list(reversed(plan)))
    assert [subquery.id for subquery in ordered] == [f"q{i}" for i in range(1500)]
