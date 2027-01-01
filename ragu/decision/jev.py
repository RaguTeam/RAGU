"""Pointwise graph navigation with a typed decision client."""
import asyncio
from collections.abc import Callable, Sequence
from typing import TypeVar

from ragu.decision.decision_model import BaseDecisionModel
from ragu.decision.types import DecisionOutput, ScoredCandidate, SingleDecision
from ragu.models.decisions import DecisionClient, PredicateAnswer, PredicateQuestion, RefusalAnswer

T = TypeVar("T")


class JevDecisionModel(BaseDecisionModel):
    question = PredicateQuestion(
        name="useful",
        instructions="Is this candidate directly useful for answering the query or for "
        "advancing the reasoning chain towards the answer?",
    )

    def __init__(self, client: DecisionClient, model: str):
        self.client = client
        self.model = model

    async def a_score_pointwise(
        self, query: str, candidates: Sequence[T], format_fn: Callable[[T], str] = str,
        state_context: str = "", threshold: float = 0.5, top_k: int | None = None,
    ) -> DecisionOutput[T]:
        texts = [format_fn(item) for item in candidates]

        async def score(index: int, item: T) -> ScoredCandidate[T]:
            state = {"query": query, "facts": state_context, "candidate": texts[index]}
            result = await self.client.decide(self.model, state=state, questions=[self.question])
            answer = result.answers[self.question.name]
            if isinstance(answer, RefusalAnswer):
                return ScoredCandidate(index, item, 0.0, False, degraded=True)
            if not isinstance(answer, PredicateAnswer):
                raise ValueError("Expected predicate probability or explicit refusal")
            return ScoredCandidate(index, item, answer.probability, answer.probability >= threshold)

        scored = list(await asyncio.gather(*(score(i, c) for i, c in enumerate(candidates))))
        scored.sort(key=lambda c: c.probability, reverse=True)
        selected = [c.item for c in scored if c.passed_threshold]
        return DecisionOutput(
            scored=scored, selected=selected[:top_k], n_calls=len(scored),
            prompt_chars=sum(map(len, texts)) + len(scored) * (
                len(query) + len(state_context) + len(self.question.instructions)
            ),
        )

    async def a_decide(self, question: str, options: Sequence[str], context: str = "") -> SingleDecision:
        raise NotImplementedError("Jev graph navigation uses pointwise scoring")

    async def a_score_listwise(self, *args, **kwargs):
        raise NotImplementedError("Jev graph navigation uses pointwise scoring")
