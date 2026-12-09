import json
from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ragu.common.prompts.default_models import GlobalSearchContextModel
from ragu.models.decisions.types import (
    DecisionResult,
    PredicateAnswer,
    PredicateQuestion,
    RefusalAnswer,
)
from ragu.search_engine.decision_global_search import DecisionGlobalSearchEngine, DecisionGlobalSearchParams
from ragu.search_engine.global_search import GlobalSearchRetrieve


def _engine(vectors, sizes, decisions, llm):
    summaries = {identifier: f"report-{identifier}" for identifier in sizes}

    async def decide(model_name, *, state, questions):
        assert model_name == "binary-relevance-model"
        question, = questions
        assert isinstance(question, PredicateQuestion)
        assert question.name == "relevant"
        pair = json.loads(state)
        answer = decisions[pair["query"], pair["summary"]]
        return DecisionResult(answers={question.name: answer}, requested_model=model_name)

    async def get_summaries(identifiers):
        return [summaries[identifier] for identifier in identifiers]

    async def get_communities(identifiers):
        return [
            None if sizes[identifier] is None else {"entity_ids": list(range(sizes[identifier]))}
            for identifier in identifiers
        ]

    async def embed_batch(texts, **_):
        return [vectors[text] for text in texts]

    index = SimpleNamespace(
        community_summary_kv_storage=SimpleNamespace(
            all_keys=AsyncMock(return_value=list(summaries)), get_by_ids=AsyncMock(side_effect=get_summaries),
        ),
        community_kv_storage=SimpleNamespace(get_by_ids=AsyncMock(side_effect=get_communities)),
    )
    embedder = SimpleNamespace(dim=2, batch_embed_text=AsyncMock(side_effect=embed_batch))
    decision_client = SimpleNamespace(decide=AsyncMock(side_effect=decide))
    return DecisionGlobalSearchEngine(
        llm=llm,
        knowledge_graph=SimpleNamespace(index=index),
        embedder=embedder,
        decision_client=decision_client,
        decision_model_name="binary-relevance-model",
        language="English",
    )


def _prompt_text(conversation):
    return "\n".join(message["content"] for message in conversation)


async def test_batch_query_filters_per_query_and_uses_stock_ratings_and_synthesis():
    left, right = "left question", "right question"
    vectors = {
        left: [1, 0], right: [0, 1],
        "report-a": [1, 0], "report-b": [3, 1], "report-c": [2, 1],
        "report-d": [1, 2], "report-e": [1, 3], "report-f": [0, 1],
    }
    decisions = {
        (left, "report-a"): PredicateAnswer(0.5),
        (left, "report-b"): PredicateAnswer(0.91),
        (left, "report-c"): PredicateAnswer(0.85),
        (left, "report-d"): PredicateAnswer(0.80),
        (right, "report-c"): PredicateAnswer(0.75),
        (right, "report-d"): PredicateAnswer(0.80),
        (right, "report-e"): PredicateAnswer(0.99),
        (right, "report-f"): PredicateAnswer(0.20),
    }
    partial_answers = {
        (left, "report-b"): GlobalSearchContextModel(reasoning="", response="mapped-b", rating=2),
        (left, "report-c"): GlobalSearchContextModel(reasoning="", response="mapped-c", rating=9),
        (right, "report-d"): GlobalSearchContextModel(reasoning="", response="mapped-d", rating=1),
        (right, "report-e"): GlobalSearchContextModel(reasoning="", response="mapped-e", rating=0),
    }
    requests = []
    synthesis = {}

    async def complete(conversations, *, output_schema, **_):
        prompts = [_prompt_text(conversation) for conversation in conversations]
        queries = [
            next(query for query in (left, right) if f"Query: {query}\n" in prompt)
            for prompt in prompts
        ]
        if output_schema is GlobalSearchContextModel:
            pairs = [
                (query, prompt.split("Context: ", 1)[1].splitlines()[0])
                for query, prompt in zip(queries, prompts)
            ]
            requests.extend(pairs)
            return [partial_answers[pair] for pair in pairs]
        assert output_schema is str
        synthesis.update(zip(queries, prompts))
        return [f"final answer for {query}" for query in queries]

    llm = SimpleNamespace(batch_chat_completion=AsyncMock(side_effect=complete))
    sizes = {identifier: 4 for identifier in "abcdef"}
    sizes.update({"b": None, "too-small": 1})
    engine = _engine(vectors, sizes, decisions, llm)

    params = DecisionGlobalSearchParams(min_cluster_size=2, candidate_top_k=4, partial_answer_top_k=2)
    responses = await engine.batch_query([left, right], params)

    assert [response.response for response in responses] == [f"final answer for {left}", f"final answer for {right}"]
    assert Counter(requests) == Counter(partial_answers.keys())
    assert "mapped-c" in synthesis[left]
    assert synthesis[left].index("mapped-c") < synthesis[left].index("mapped-b")
    assert "mapped-d" in synthesis[right]
    assert "mapped-e" not in synthesis[right]
    assert all("report-" not in prompt for prompt in synthesis.values())

    expected_ids = [["c", "b"], ["d"]]
    for query, response, insight_ids in zip((left, right), responses, expected_ids):
        retrieval = response.retrieval
        assert isinstance(retrieval, GlobalSearchRetrieve)
        assert retrieval.query == query
        assert retrieval.metrics["insight_community_ids"] == insight_ids
        candidates = {row["community_id"]: row for row in retrieval.metrics["community_candidates"]}
        expected_probabilities = {
            report.removeprefix("report-"): decision.probability
            for (q, report), decision in decisions.items() if q == query
        }
        assert {identifier: row["relevance_probability"] for identifier, row in candidates.items()} == expected_probabilities
        selected = {identifier for identifier, row in candidates.items() if row["selected_for_partial_answer"]}
        assert selected == {report.removeprefix("report-") for q, report in partial_answers if q == query}


async def test_stream_query_skips_refusal_and_streams_stock_synthesis():
    query = "stream question"
    llm = SimpleNamespace(batch_chat_completion=AsyncMock(return_value=[
        GlobalSearchContextModel(reasoning="", response="mapped-relevant", rating=4),
    ]))
    synthesis = []

    async def stream(conversation):
        synthesis.append(_prompt_text(conversation))
        yield "streamed "
        yield "answer"

    llm.stream_chat_completion = stream
    engine = _engine(
        {query: [1, 0], "report-refused": [1, 0], "report-relevant": [0, 1]},
        {"refused": 2, "relevant": 2},
        {(query, "report-refused"): RefusalAnswer(), (query, "report-relevant"): PredicateAnswer(0.7)},
        llm,
    )

    params = DecisionGlobalSearchParams(candidate_top_k=None, partial_answer_top_k=None)
    events = [event async for event in engine.stream_query(query, params)]

    assert "".join(event.delta for event in events) == "streamed answer"
    assert all(event.retrieval.metrics["insight_community_ids"] == ["relevant"] for event in events)
    llm.batch_chat_completion.assert_awaited_once()
    map_prompt, = llm.batch_chat_completion.await_args.args[0]
    assert "report-relevant" in _prompt_text(map_prompt)
    assert "report-refused" not in _prompt_text(map_prompt)
    assert len(synthesis) == 1
    assert "mapped-relevant" in synthesis[0]
    assert "report-refused" not in synthesis[0]


@pytest.mark.parametrize("minimum_size", [1, 2])
async def test_single_query_still_synthesizes_when_no_candidate_is_selected(minimum_size):
    query = "uncovered question"
    llm = SimpleNamespace(batch_chat_completion=AsyncMock(return_value=["insufficient context"]))
    engine = _engine(
        {query: [1, 0], "report-small": [1, 0]}, {"small": 1},
        {(query, "report-small"): PredicateAnswer(0.3)}, llm,
    )

    response = await engine.query(query, DecisionGlobalSearchParams(min_cluster_size=minimum_size))

    assert response.response == "insufficient context"
    assert response.retrieval.result.insights == []
    assert response.retrieval.metrics["insight_community_ids"] == []
    llm.batch_chat_completion.assert_awaited_once()
    assert llm.batch_chat_completion.await_args.kwargs["output_schema"] is str
    final_prompt, = llm.batch_chat_completion.await_args.args[0]
    assert "report-small" not in _prompt_text(final_prompt)
    if minimum_size == 2:
        assert response.retrieval.metrics["community_candidates"] == []


async def test_cached_report_embedding_refreshes_when_its_text_changes():
    query = "cache question"
    llm = SimpleNamespace(batch_chat_completion=AsyncMock())
    engine = _engine(
        {query: [1, 0], "report-a": [1, 0], "report-a-updated": [-1, 0], "report-b": [0, 1]},
        {"a": 1, "b": 1},
        {(query, "report-a"): PredicateAnswer(0.1), (query, "report-b"): PredicateAnswer(0.1)},
        llm,
    )
    params = DecisionGlobalSearchParams(candidate_top_k=1)

    first = await engine.search(query, params)
    repeat = await engine.search(query, params)
    storage = engine.knowledge_graph.index.community_summary_kv_storage
    storage.get_by_ids.side_effect = lambda identifiers: [
        {"a": "report-a-updated", "b": "report-b"}[identifier] for identifier in identifiers
    ]
    updated = await engine.search(query, params)

    assert [
        result.metrics["community_candidates"][0]["community_id"] for result in (first, repeat, updated)
    ] == ["a", "a", "b"]
    embedded = [text for call in engine.embedder.batch_embed_text.await_args_list for text in call.args[0]]
    assert Counter(embedded) == {query: 3, "report-a": 1, "report-a-updated": 1, "report-b": 1}
    llm.batch_chat_completion.assert_not_awaited()
