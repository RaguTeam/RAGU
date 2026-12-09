import asyncio
import json
from dataclasses import dataclass
from typing import Literal

import numpy as np
from typing_extensions import override

from ragu.common.prompts.messages import render
from ragu.common.prompts.prompt_storage import DEFAULT_PROMPT_TEMPLATES
from ragu.graph.knowledge_graph import KnowledgeGraph
from ragu.models.decisions import DecisionClient, PredicateAnswer, PredicateQuestion, RefusalAnswer
from ragu.models.embedder import Embedder
from ragu.models.llm import LLM
from ragu.search_engine.global_search import (
    GlobalSearchEngine,
    GlobalSearchParams,
    GlobalSearchResult,
    GlobalSearchRetrieve,
)


_RELEVANCE_PROMPT = "decision_global_search_relevance"


@dataclass
class DecisionGlobalSearchParams(GlobalSearchParams):
    """Control the embedding shortlist and partial-answer budget.

    :param candidate_top_k: Maximum reports evaluated by the decision client.
        Set to ``None`` to evaluate all eligible reports.
    :param partial_answer_top_k: Maximum positive reports sent for partial
        answer generation. Set to ``None`` to keep all positives.
    :param relevance_threshold: Require a relevance probability strictly
        greater than this value, which must be in [0.5, 1].
    """

    candidate_top_k: int | None = 64
    partial_answer_top_k: int | None = 16
    relevance_threshold: float = 0.5

    def __post_init__(self) -> None:
        for name, value in (
            ("candidate_top_k", self.candidate_top_k),
            ("partial_answer_top_k", self.partial_answer_top_k),
        ):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer or None")
        if not 0.5 <= self.relevance_threshold <= 1:
            raise ValueError("relevance_threshold must be between 0.5 and 1")


@dataclass(slots=True)
class _Candidate:
    community_id: str
    summary: str
    similarity: float | None = None
    relevance_probability: float | None = None
    selected_for_partial_answer: bool = False


class DecisionGlobalSearchEngine(GlobalSearchEngine):
    """Generate global-search insights only for reports that pass relevance screening.

    :param llm: Generator for partial answers and final synthesis.
    :param knowledge_graph: Graph containing stored community reports.
    :param embedder: Dense embedder shared by queries and reports.
    :param decision_client: Client that scores a binary relevance predicate.
    :param decision_model_name: Model identifier understood by the decision client.
    """

    def __init__(
        self,
        llm: LLM,
        knowledge_graph: KnowledgeGraph,
        embedder: Embedder,
        decision_client: DecisionClient,
        decision_model_name: str,
        language: str | None = None,
        max_context_length: int | None = None,
        tokenizer_backend: Literal["tiktoken", "local"] | None = None,
        tokenizer_model: str | None = None,
    ):
        super().__init__(
            llm, knowledge_graph, language, max_context_length, tokenizer_backend, tokenizer_model,
        )
        self.update_prompt(_RELEVANCE_PROMPT, DEFAULT_PROMPT_TEMPLATES[_RELEVANCE_PROMPT])
        self.embedder = embedder
        self.decision_client = decision_client
        self.decision_model_name = decision_model_name
        self._report_vectors: dict[str, tuple[str, np.ndarray]] = {}
        self._report_vector_lock = asyncio.Lock()

    async def _embed_normalized(self, texts: list[str]) -> np.ndarray:
        vectors = np.asarray(await self.embedder.batch_embed_text(texts), dtype=np.float32)
        if vectors.shape != (len(texts), self.embedder.dim) or not np.isfinite(vectors).all():
            raise ValueError("DecisionGlobalSearch received invalid embeddings")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)

    async def _get_report_vectors(self, reports: list[tuple[str, str]]) -> np.ndarray:
        async with self._report_vector_lock:
            missing = [
                (community_id, summary)
                for community_id, summary in reports
                if community_id not in self._report_vectors
                or self._report_vectors[community_id][0] != summary
            ]
            if missing:
                vectors = await self._embed_normalized([summary for _, summary in missing])
                self._report_vectors.update({
                    community_id: (summary, vector)
                    for (community_id, summary), vector in zip(missing, vectors, strict=True)
                })
            self._report_vectors = {community_id: self._report_vectors[community_id] for community_id, _ in reports}
            return np.stack([vector for _, vector in self._report_vectors.values()])

    async def _shortlist(
        self, queries: list[str], reports: list[tuple[str, str]], limit: int | None,
    ) -> list[list[_Candidate]]:
        if limit is None or limit >= len(reports):
            return [[_Candidate(community_id, summary) for community_id, summary in reports] for _ in queries]

        report_vectors = await self._get_report_vectors(reports)
        query_vectors = await self._embed_normalized(queries)
        similarities = query_vectors @ report_vectors.T
        ranks = np.argsort(-similarities, axis=1, kind="stable")[:, :limit]
        return [
            [
                _Candidate(*reports[index], similarity=float(scores[index]))
                for index in order
            ]
            for scores, order in zip(similarities, ranks, strict=True)
        ]

    async def _score_candidate(
        self, query: str, candidate: _Candidate, question: PredicateQuestion,
    ) -> None:
        decision = await self.decision_client.decide(
            self.decision_model_name,
            state=json.dumps({"query": query, "summary": candidate.summary}, ensure_ascii=False),
            questions=[question],
        )
        answer = decision.answers.get(question.name)
        if isinstance(answer, RefusalAnswer):
            return
        if not isinstance(answer, PredicateAnswer) or not 0 <= answer.probability <= 1:
            raise ValueError(f"Invalid relevance decision for community {candidate.community_id!r}")
        candidate.relevance_probability = answer.probability

    @override
    async def batch_search(
        self, queries: list[str], params: GlobalSearchParams | None = None,
    ) -> list[GlobalSearchRetrieve]:
        """Return stock global-search insights generated from the screened reports."""
        if not queries:
            return []

        options = params if isinstance(params, DecisionGlobalSearchParams) else DecisionGlobalSearchParams(
            min_cluster_size=params.min_cluster_size if params else GlobalSearchParams().min_cluster_size,
        )
        reports = await self._get_community_reports(options.min_cluster_size)
        candidates_by_query = await self._shortlist(queries, reports, options.candidate_top_k)
        if reports:
            instruction = self.get_prompt(_RELEVANCE_PROMPT)
            messages = render(instruction.messages, language=self.language)[0]
            question = PredicateQuestion(
                name="relevant",
                instructions="\n".join(message.content for message in messages),
            )
            await asyncio.gather(*(
                self._score_candidate(query, candidate, question)
                for query, candidates in zip(queries, candidates_by_query, strict=True)
                for candidate in candidates
            ))

        selected_by_query = []
        for candidates in candidates_by_query:
            positives = [
                candidate for candidate in candidates
                if candidate.relevance_probability is not None
                and candidate.relevance_probability > options.relevance_threshold
            ]
            selected = sorted(positives, key=lambda item: item.relevance_probability or 0.0, reverse=True)[
                :options.partial_answer_top_k
            ]
            for candidate in selected:
                candidate.selected_for_partial_answer = True
            selected_by_query.append(selected)

        pairs = [
            (query, candidate.summary)
            for query, selected in zip(queries, selected_by_query, strict=True)
            for candidate in selected
        ]
        answers = await self._batch_meta_responses(
            [query for query, _ in pairs], [summary for _, summary in pairs],
        )
        if len(answers) != len(pairs):
            raise ValueError("Expected one partial-answer result per selected community")

        results = []
        start = 0
        for query, candidates, selected in zip(queries, candidates_by_query, selected_by_query, strict=True):
            end = start + len(selected)
            rated = sorted(
                (
                    (candidate.community_id, answer)
                    for candidate, answer in zip(selected, answers[start:end], strict=True)
                    if answer is not None and answer.rating > 0
                ),
                key=lambda item: item[1].rating,
                reverse=True,
            )
            start = end
            insights = [answer for _, answer in rated]
            results.append(GlobalSearchRetrieve(
                query=query,
                result=GlobalSearchResult(insights=insights),
                metrics={
                    **{f"insight_{index}_rating": answer.rating for index, answer in enumerate(insights)},
                    "insight_community_ids": [community_id for community_id, _ in rated],
                    "community_candidates": [
                        {
                            "community_id": candidate.community_id,
                            "similarity": candidate.similarity,
                            "relevance_probability": candidate.relevance_probability,
                            "selected_for_partial_answer": candidate.selected_for_partial_answer,
                        }
                        for candidate in candidates
                    ],
                },
            ))
        return results
