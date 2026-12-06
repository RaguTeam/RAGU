from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import preprocess


@pytest.fixture(autouse=True)
def isolated_mineru_home(monkeypatch, tmp_path):
    monkeypatch.setenv("MINERU_HOME", str(tmp_path / "mineru-home"))
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")


def test_recursive_conversion_filters_and_preserves_layout(tmp_path):
    source = tmp_path / "raw"
    (source / "nested").mkdir(parents=True)
    (source / "nested" / "report.PDF").touch()
    (source / "other.docx").touch()
    (source / "notes.md").touch()

    def save(writer):
        writer.write("markdown.md", b"converted")

    client = Mock()
    client.parse.return_value = SimpleNamespace(save=save)
    output = tmp_path / "parsed"
    assert preprocess.parse_from_folder(client, source, output, {"pdf"}) == (1, 0)
    client.parse.assert_called_once_with(str(source / "nested" / "report.PDF"))
    assert (output / "nested" / "report" / "markdown.md").read_text() == "converted"
    assert not (output / "other").exists()


@pytest.mark.parametrize("failure", ["parse", "save"])
def test_failed_file_does_not_stop_remaining_files(tmp_path, failure):
    source = tmp_path / "raw"
    source.mkdir()
    for name in ("a.pdf", "b.pdf"):
        (source / name).touch()
    parsed = Mock()
    client = Mock()
    if failure == "parse":
        client.parse.side_effect = [RuntimeError("conversion failed"), parsed]
    else:
        client.parse.return_value = parsed
        parsed.save.side_effect = [OSError("write failed"), None]
    assert preprocess.parse_from_folder(client, source, tmp_path / "parsed") == (1, 1)
    assert client.parse.call_count == 2


def test_ambiguous_names_rejected_before_conversion(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    (source / "report.pdf").touch()
    (source / "report.docx").touch()
    client = Mock()
    with pytest.raises(ValueError, match="same output path"):
        preprocess.parse_from_folder(client, source, tmp_path / "parsed")
    client.parse.assert_not_called()
    assert not (tmp_path / "parsed").exists()


@pytest.mark.parametrize("invalid_output", ["same", "nested", "file"])
def test_invalid_output_rejected(tmp_path, invalid_output):
    source = tmp_path / "raw"
    source.mkdir()
    output = {"same": source, "nested": source / "parsed", "file": tmp_path / "file"}[invalid_output]
    if invalid_output == "file":
        output.touch()
    with pytest.raises(ValueError):
        preprocess.parse_from_folder(Mock(), source, output)


def test_missing_source_and_unsupported_extension_rejected(tmp_path):
    source = tmp_path / "missing"
    with pytest.raises(ValueError, match="Input directory"):
        preprocess.parse_from_folder(Mock(), source, tmp_path / "parsed")
    source.mkdir()
    with pytest.raises(ValueError, match="Unsupported extensions"):
        preprocess.parse_from_folder(Mock(), source, tmp_path / "parsed", {"txt"})


@pytest.mark.parametrize("failing", [False, True])
def test_cli_exit_status_and_client_configuration(tmp_path, monkeypatch, failing):
    source = tmp_path / "raw"
    source.mkdir()
    (source / "report.pdf").touch()
    client = Mock()
    if failing:
        client.parse.side_effect = RuntimeError("server unavailable")
    factory = Mock(return_value=client)
    monkeypatch.setattr(preprocess, "MinerUApiParser", factory)
    assert preprocess.main([
        "--input", str(source), "--output", str(tmp_path / "parsed"),
        "--api-url", "http://mineru:8000", "--tier", "flash", "--extensions", ".PDF",
    ]) == int(failing)
    factory.assert_called_once_with(
        api_url="http://mineru:8000", tier="flash", include_images=True,
    )


def test_cli_invalid_input_exits_with_two(tmp_path, monkeypatch):
    monkeypatch.setattr(preprocess, "MinerUApiParser", Mock())
    with pytest.raises(SystemExit) as error:
        preprocess.main(["--input", str(tmp_path / "missing"), "--output", str(tmp_path / "parsed")])
    assert error.value.code == 2


def test_empty_selection_does_not_call_server(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    client = Mock()
    assert preprocess.parse_from_folder(client, source, tmp_path / "parsed") == (0, 0)
    client.parse.assert_not_called()


def test_cli_accepts_real_sdk_configuration_without_contacting_server(tmp_path, monkeypatch):
    source = tmp_path / "raw"
    source.mkdir()
    parse = Mock(side_effect=AssertionError("Empty selection must not contact the server"))
    monkeypatch.setattr(preprocess.MinerUApiParser, "parse", parse)
    assert preprocess.main(["--input", str(source), "--output", str(tmp_path / "parsed")]) == 0
    parse.assert_not_called()


def test_real_mineru_native_html_and_csv(tmp_path):
    from mineru.parser import MinerUParser

    source = tmp_path / "raw"
    source.mkdir()
    (source / "page.html").write_text(
        "<html><body><h1>Report</h1><p>Alpha value is 42.</p>"
        "<table><tr><th>Item</th><th>Value</th></tr>"
        "<tr><td>Alpha</td><td>42</td></tr></table></body></html>", encoding="utf-8",
    )
    (source / "values.csv").write_text("item,value\nAlpha,42\n", encoding="utf-8")
    output = tmp_path / "parsed"
    client = MinerUParser(tier="flash", image_analysis=False)
    assert preprocess.parse_from_folder(client, source, output) == (2, 0)
    for name in ("page", "values"):
        markdown = (output / name / "markdown.md").read_text(encoding="utf-8")
        assert "Alpha" in markdown and "42" in markdown
        assert (output / name / "structured_content.json").is_file()
