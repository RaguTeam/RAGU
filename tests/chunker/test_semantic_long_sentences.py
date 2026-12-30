from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ragu.chunker.chunkers import SemanticTextChunker


class _Tokenizer:
    def encode(self, text, *, add_special_tokens=True, truncation=False):
        assert add_special_tokens and truncation is False
        return list(range(len(text) + 2))


def _chunker(budget):
    chunker = SemanticTextChunker.__new__(SemanticTextChunker)
    chunker.max_chunk_size = budget
    chunker.model = SimpleNamespace(tokenizer=_Tokenizer())
    chunker._embed = Mock(return_value=np.array([[1.0, 0.0]]))
    return chunker


@pytest.mark.parametrize("text", ["word " * 100 + "end.", "x" * 100 + ".", "Привет🙂" * 20 + "."])
def test_long_single_sentence_obeys_budget_and_keeps_all_content(text):
    chunker = _chunker(12)
    chunks = chunker.split(text)
    assert all(len(chunker.model.tokenizer.encode(chunk.content)) <= 12 for chunk in chunks)
    assert "".join(c.content for c in chunks).replace(" ", "") == text.replace(" ", "")
    assert all(chunk.content for chunk in chunks)
    assert [chunk.chunk_order_idx for chunk in chunks] == list(range(len(chunks)))
    assert len({chunk.doc_id for chunk in chunks}) == 1


def test_word_boundaries_are_preferred():
    chunks = _chunker(12).split("Alpha beta gamma delta.")
    assert [chunk.content for chunk in chunks] == ["Alpha beta", "gamma", "delta."]


def test_short_sentence_is_unchanged():
    assert [chunk.content for chunk in _chunker(12).split("Short.")] == ["Short."]


def test_impossible_budget_raises_instead_of_looping():
    with pytest.raises(ValueError, match="cannot fit"):
        _chunker(2).split("Text.")


def test_non_monotonic_token_counts_do_not_reject_a_fitting_prefix():
    class NonMonotonicTokenizer(_Tokenizer):
        def encode(self, text, **kwargs):
            count = (1 + len(text) - 2 if text.startswith("删除")
                     else sum(2 if character in "删除" else 1 for character in text))
            return list(range(count + 2))

    chunker = _chunker(3)
    chunker.model.tokenizer = NonMonotonicTokenizer()
    chunks = chunker.split("删除xxx")
    assert [chunk.content for chunk in chunks] == ["删除", "x", "x", "x"]
    assert all(len(chunker.model.tokenizer.encode(chunk.content)) <= 3 for chunk in chunks)


@pytest.mark.parametrize("budget", [0, -1])
def test_invalid_budget_is_rejected_before_loading_model(budget):
    with pytest.raises(ValueError, match="positive integer"):
        SemanticTextChunker("unused", budget)
