import numpy as np
import pytest

from ragu.chunker.chunkers import SemanticTextChunker


class _Tokenizer:
    def encode(self, text, *, add_special_tokens=True, truncation=False):
        assert add_special_tokens
        assert truncation is False
        return list(range(len(text.split()) + 2))


class _Model:
    tokenizer = _Tokenizer()

    def tokenize(self, texts):
        # Model preprocessing clips the sequence and preserves the batch axis.
        return {"input_ids": np.zeros((len(texts), 3), dtype=int)}


def _chunker(budget):
    chunker = SemanticTextChunker.__new__(SemanticTextChunker)
    chunker.model = _Model()
    chunker.max_chunk_size = budget
    return chunker


@pytest.mark.parametrize("budget", [3, 5, 8])
def test_full_token_length_controls_splitting(budget):
    chunker = _chunker(budget)
    sentences = ["One.", "Two.", "Three.", "Four."]
    chunks = chunker._merge_sentences(sentences, np.array([0.1, 0.9, 0.2]))
    assert all(len(chunker.model.tokenizer.encode(chunk)) <= budget for chunk in chunks)
    assert " ".join(chunks) == " ".join(sentences)


def test_weakest_boundary_is_preserved():
    chunks = _chunker(4)._merge_sentences(["One.", "Two.", "Three."], np.array([0.9, 0.1]))
    assert chunks == ["One. Two.", "Three."]


def test_deep_unbalanced_splits_do_not_overflow_recursion():
    sentences = [f"Word{i}." for i in range(1200)]
    chunks = _chunker(3)._merge_sentences(sentences, np.ones(len(sentences) - 1))
    assert chunks == sentences
