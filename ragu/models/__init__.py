from ragu.models.llm import LLM, LLMOpenAI
from ragu.models.embedder import Embedder, EmbedderOpenAI
from ragu.models.openai import CachedAsyncOpenAI
from ragu.models.scorer import Scorer, ScorerOpenAI
from ragu.models.caching import ResponseCachingMixin
from ragu.models.typesafe import TypeSafeClient
from ragu.models.decisions import (
    ChoiceAnswer,
    ChoiceOption,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionClient,
    DecisionQuestion,
    DecisionResult,
    DecisionState,
    PredicateAnswer,
    PredicateQuestion,
    RefusalAnswer,
    ScoreAnswer,
    ScoreLevel,
    ScoreQuestion,
)

__all__ = [
    'LLM',
    'LLMOpenAI',
    'Embedder',
    'EmbedderOpenAI',
    'CachedAsyncOpenAI',
    'Scorer',
    'ScorerOpenAI',
    'ResponseCachingMixin',
    'TypeSafeClient',
    'ChoiceAnswer',
    'ChoiceOption',
    'ChoiceQuestion',
    'DecisionAnswer',
    'DecisionClient',
    'DecisionQuestion',
    'DecisionResult',
    'DecisionState',
    'PredicateAnswer',
    'PredicateQuestion',
    'RefusalAnswer',
    'ScoreAnswer',
    'ScoreLevel',
    'ScoreQuestion',
    'EntityDecider',
    'EntityDecision',
    'EntityDecisionBatch',
    'FridaEntityDecider',
    'LLMEntityAlignmentDecider',
]

_DECIDER_NAMES = frozenset((
    'EntityDecider',
    'EntityDecision',
    'EntityDecisionBatch',
    'FridaEntityDecider',
    'LLMEntityAlignmentDecider',
))


def __getattr__(name):
    if name in _DECIDER_NAMES:
        # Deferred: ``ragu.models.entity_deciders`` imports ``ragu.common.base``, which
        # re-enters this package while ``ragu.common.base`` is still initializing.
        from ragu.models import entity_deciders
        return getattr(entity_deciders, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
