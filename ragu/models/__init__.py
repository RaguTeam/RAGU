from ragu.models.caching import ResponseCachingMixin
from ragu.models.decision_client import (
    DecisionClient,
    HTTPDecisionClient,
)
from ragu.models.embedder import Embedder, EmbedderOpenAI
from ragu.models.llm import LLM, LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI
from ragu.models.scorer import Scorer, ScorerOpenAI

__all__ = [
    'LLM',
    'CachedAsyncOpenAI',
    'DecisionClient',
    'EntityDecider',
    'EntityDecision',
    'EntityDecisionBatch',
    'Embedder',
    'EmbedderOpenAI',
    'FridaEntityDecider',
    'HTTPDecisionClient',
    'LLMEntityAlignmentDecider',
    'LLMOpenAI',
    'ResponseCachingMixin',
    'Scorer',
    'ScorerOpenAI',
]

_DECISION_NAMES = frozenset((
    'EntityDecider',
    'EntityDecision',
    'EntityDecisionBatch',
    'FridaEntityDecider',
    'LLMEntityAlignmentDecider',
))


def __getattr__(name):
    if name in _DECISION_NAMES:
        # Deferred: ``ragu.models.decisions`` imports ``ragu.common.base``, which
        # re-enters this package while ``ragu.common.base`` is still initializing.
        from ragu.models import decisions
        return getattr(decisions, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
