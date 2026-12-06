from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ragu.chunker.markdown_chunkers import RecursiveMarkdownChunker
from ragu.chunker.types import CodeChunk, Document, FormulaChunk, TableChunk, TextChunk


@pytest.mark.parametrize("literal", ["$$x$$", "<table>example</table>", "![literal](image.png)"])
@pytest.mark.parametrize("ticks", ["`", "``", "```"])
def test_inline_objects_remain_literal_text(literal, ticks):
    text = f"Use {ticks}{literal}{ticks} as literal code."
    chunks = RecursiveMarkdownChunker().split(text)
    assert all(isinstance(chunk, TextChunk) for chunk in chunks)
    assert literal in " ".join(chunk.content for chunk in chunks)


def test_backticks_inside_a_longer_code_span_do_not_close_it():
    chunks = RecursiveMarkdownChunker().split("Use ``a ` $$x$$`` literally.")
    assert all(isinstance(chunk, TextChunk) for chunk in chunks)


def test_multiline_inline_code_remains_literal():
    chunks = RecursiveMarkdownChunker().split("Use `first\n$$x$$` literally.")
    assert all(isinstance(chunk, TextChunk) for chunk in chunks)


def test_single_line_triple_backticks_at_line_start_are_inline_code():
    chunks = RecursiveMarkdownChunker().split("```$$literal$$```")
    assert len(chunks) == 1
    assert isinstance(chunks[0], TextChunk)


@pytest.mark.parametrize("slashes, protected", [(1, False), (2, True)])
def test_escaped_opening_backticks_follow_backslash_parity(slashes, protected):
    text = "Use " + "\\" * slashes + "`$$x$$` literally."
    chunks = RecursiveMarkdownChunker().split(text)
    assert any(isinstance(chunk, FormulaChunk) for chunk in chunks) is not protected


def test_unmatched_backtick_does_not_hide_real_formula():
    chunks = RecursiveMarkdownChunker().split("An unmatched ` marker then $$real$$.")
    assert [chunk.content for chunk in chunks if isinstance(chunk, FormulaChunk)] == ["real"]


def test_inline_code_cannot_cross_a_paragraph_boundary():
    chunks = RecursiveMarkdownChunker().split("Unmatched ` marker.\n\n$$real$$ then `.")
    assert [chunk.content for chunk in chunks if isinstance(chunk, FormulaChunk)] == ["real"]


@pytest.mark.parametrize("boundary", ["# Heading\n", "- Item ", "1. Item ", "> Quote ", "---\n"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_inline_code_cannot_hide_objects_in_a_following_block(boundary, newline):
    text = ("Unmatched ` marker.\n" + boundary + "$$real$$ then `.").replace("\n", newline)
    chunks = RecursiveMarkdownChunker().split(text)
    assert [chunk.content for chunk in chunks if isinstance(chunk, FormulaChunk)] == ["real"]


@pytest.mark.parametrize("text", [
    "> Use `first\n> $$literal$$` as code.",
    "- Use `first\n  $$literal$$` as code.",
    "1. Use `first\n   $$literal$$` as code.",
])
def test_multiline_inline_code_inside_a_container_remains_literal(text):
    chunks = RecursiveMarkdownChunker().split(text)
    assert all(isinstance(chunk, TextChunk) for chunk in chunks)


def test_real_objects_after_inline_code_are_still_found():
    chunks = RecursiveMarkdownChunker().split("Use `$$literal$$`, then $$actual$$.")
    assert [chunk.content for chunk in chunks if isinstance(chunk, FormulaChunk)] == ["actual"]


def test_table_content_is_restored_from_original_source():
    text = "<table><tr><td>`$$literal$$`</td></tr></table>"
    chunks = RecursiveMarkdownChunker().split(text)
    assert len(chunks) == 1
    assert isinstance(chunks[0], TableChunk)
    assert chunks[0].content == text


def test_formula_content_is_restored_from_original_source():
    chunks = RecursiveMarkdownChunker().split("$$`x` + y$$")
    assert len(chunks) == 1
    assert isinstance(chunks[0], FormulaChunk)
    assert chunks[0].content == "`x` + y"


def test_fenced_code_is_preserved_and_shields_objects():
    chunks = RecursiveMarkdownChunker().split("```python\ntext = '`$$literal$$`'\n```\n")
    assert len(chunks) == 1
    assert isinstance(chunks[0], CodeChunk)
    assert chunks[0].content == "text = '`$$literal$$`'"


@pytest.mark.parametrize("text", [
    "- ```python\n  print('$$literal$$')\n  ```\n",
    "1. ```python\n   print('$$literal$$')\n   ```\n",
    "> ```python\n> print('$$literal$$')\n> ```\n",
    "> - ```python\n>   print('$$literal$$')\n>   ```\n",
])
def test_fenced_code_in_markdown_containers_remains_a_code_object(text):
    chunks = RecursiveMarkdownChunker().split(text)
    code = [chunk for chunk in chunks if isinstance(chunk, CodeChunk)]
    assert len(code) == 1
    assert "$$literal$$" in code[0].content
    assert not any(isinstance(chunk, FormulaChunk) for chunk in chunks)


def test_multiline_triple_backtick_inline_code_is_still_literal():
    chunks = RecursiveMarkdownChunker().split("Use ```first\n$$literal$$``` as code.")
    assert all(isinstance(chunk, TextChunk) for chunk in chunks)


async def test_literal_images_do_not_trigger_file_access_or_llm(tmp_path):
    llm = SimpleNamespace(batch_chat_completion=AsyncMock())
    chunks = await RecursiveMarkdownChunker(llm=llm).a_split(
        Document("Use `![literal](../secret.png)` as an example.", folder=str(tmp_path)),
    )
    assert all(isinstance(chunk, TextChunk) for chunk in chunks)
    llm.batch_chat_completion.assert_not_called()
