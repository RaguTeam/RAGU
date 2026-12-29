import pytest

from ragu.chunker.chunkers import SimpleChunker


def test_long_sentence_is_split_without_losing_characters():
    text = "a" * 100 + "."
    chunks = SimpleChunker(10).split(text)
    assert all(0 < len(chunk.content) <= 10 for chunk in chunks)
    assert "".join(chunk.content for chunk in chunks) == text
    assert [chunk.chunk_order_idx for chunk in chunks] == list(range(len(chunks)))


def test_overlap_is_part_of_the_character_budget():
    chunks = SimpleChunker(10, overlap=5).split("Alpha. Bravo.")
    assert chunks[0].content == "Alpha."
    assert all(len(chunk.content) <= 10 for chunk in chunks)
    assert chunks[-1].content.endswith("Bravo.")
    for left, right in zip(chunks, chunks[1:]):
        assert right.content.startswith(left.content[-5:].strip())


def test_word_boundaries_are_preferred_when_a_sentence_is_too_long():
    chunks = SimpleChunker(10).split("Alpha beta gamma delta.")
    assert [chunk.content for chunk in chunks] == ["Alpha beta", "gamma", "delta."]


@pytest.mark.parametrize("size", [1, 2, 10, 25])
def test_small_budgets_and_large_overlaps_make_progress(size):
    text = "Русский текст. Another sentence. " + "x" * 70
    chunks = SimpleChunker(size, overlap=size - 1).split(text)
    assert 0 < len(chunks) <= 2 * len(text)
    assert all(0 < len(chunk.content) <= size for chunk in chunks)


@pytest.mark.parametrize("size, overlap", [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)])
def test_invalid_budgets_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        SimpleChunker(size, overlap)
