from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ragu.chunker.chunkers import SemanticTextChunker


def _chunker():
    chunker = SemanticTextChunker.__new__(SemanticTextChunker)
    chunker.max_chunk_size = 100
    chunker.model = SimpleNamespace(
        encode=Mock(side_effect=AssertionError("empty input reached model")),
        tokenizer=SimpleNamespace(encode=lambda text, **kwargs: text.split() + ["CLS", "SEP"]),
    )
    return chunker


@pytest.mark.parametrize("document", ["", " ", "\n\t", "\r\n"])
def test_blank_documents_produce_no_chunks_and_no_model_calls(document):
    chunker = _chunker()
    assert chunker.split(document) == []
    chunker.model.encode.assert_not_called()


def test_blank_documents_in_a_batch_are_skipped_without_affecting_valid_text():
    chunker = _chunker()
    chunker._embed = Mock(return_value=np.array([[1.0, 0.0]]))
    chunks = chunker.split(["", "Valid text.", " \t"])
    assert [chunk.content for chunk in chunks] == ["Valid text."]
    assert chunks[0].chunk_order_idx == 0
    chunker._embed.assert_called_once_with(["Valid text."])
