import pytest

from ragu.chunker.markdown_chunkers import RecursiveMarkdownChunker
from ragu.chunker.types import Document, FormulaChunk, TextChunk
from ragu.chunker.utils import Span, mask


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_mask_preserves_offsets_and_line_breaks(newline):
    text = f"before{newline}secret{newline}after"
    result = mask(text, [Span(0, len(text), TextChunk, text)])
    assert len(result) == len(text)
    assert [i for i, char in enumerate(result) if char in "\r\n"] == [
        i for i, char in enumerate(text) if char in "\r\n"
    ]
    assert not result.strip()


def test_heading_after_pipe_table_starts_a_new_section():
    text = "# First\n| A | B |\n|---|---|\n| 1 | 2 |\n## Second\nBody.\n\n$$x$$"
    chunks = RecursiveMarkdownChunker().split(Document(text, id="document"))
    body = next(chunk for chunk in chunks if "Body." in chunk.content)
    formula = next(chunk for chunk in chunks if isinstance(chunk, FormulaChunk))
    assert body.content == "Body."
    assert body.metadata["section"] == formula.metadata["section"] == "Second"
    assert [chunk.chunk_order_idx for chunk in chunks] == list(range(len(chunks)))


def test_heading_inside_code_remains_hidden():
    chunks = RecursiveMarkdownChunker().split("# Real\n```\n## Fake\n```\nTail.")
    assert all(chunk.metadata["section"] == "Real" for chunk in chunks)
