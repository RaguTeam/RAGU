# Document conversion with MinerU

A standalone tool for converting PDFs, images, Office documents, HTML, and
spreadsheets into Markdown, structured JSON, and images. It runs before graph
construction in its own environment. RAGU does not install or import MinerU.

RAGU supports Python 3.10–3.14. This tool uses Python 3.11–3.14 and MinerU
**4.2.3**, pinned along with its dependencies in `uv.lock`.
Python 3.12 is recommended for the tool.

## Usage

Run the following commands from the repository root. You need `uv` and a
reachable **MinerU 4.2.3** API server. A self-hosted server normally does not
require a key; set `MINERU_API_KEY` if your server requires authentication.

```bash
uv run --project tools/preprocess --python 3.12 --locked \
  python tools/preprocess/preprocess.py \
  --input data/raw --output data/parsed \
  --api-url http://127.0.0.1:8000 --tier standard
```

`uv` creates a separate environment at `tools/preprocess/.venv`. The `--input`
and `--output` paths are relative to the current working directory. To select
specific formats:

```bash
uv run --project tools/preprocess --python 3.12 --locked \
  python tools/preprocess/preprocess.py \
  --input data/raw --output data/parsed --extensions pdf .DOCX
```

| Argument | Meaning |
|---|---|
| `--input` | Existing input directory, searched recursively |
| `--output` | Output directory outside the input directory |
| `--api-url` | Defaults to `http://127.0.0.1:8000` |
| `--tier` | `flash`, `basic`, `standard` (default), or `advanced` |
| `--extensions` | Extension filter; case-insensitive, leading dot optional |

Without a filter, the tool processes PDF, images (`png`, `jpg`, `jpeg`, `webp`,
`gif`, `bmp`, `tiff`, `jp2`), Office (`doc`, `docx`, `ppt`, `pptx`, `xls`,
`xlsx`, `rtf`), OpenDocument (`odt`, `ods`, `odp`), `epub`, `ofd`, web
(`html`, `htm`, `shtml`, `mhtml`, `mht`), `csv`, and `tsv`.
Plain `txt` and `md` files can be read directly by RAGU.

Each document gets its own output directory:

```text
data/raw/reports/q1.pdf -> data/parsed/reports/q1/
  markdown.md
  structured_content.json
  middle_json.json
  ... document images
```

Individual file errors are logged, and processing continues with the remaining
files. A summary reports the success and failure counts. Exit codes: `0` for
success (including an empty selection), `1` for conversion failures, and `2` for
invalid arguments or paths. Documents sharing an output path (`a.pdf` and
`a.docx` in the same directory) are rejected before processing starts.
Rerunning into the same output directory does not remove previous results;
use a new directory for a clean conversion.

## Using the results in RAGU

In your regular RAGU environment, including Python 3.10:

```python
from ragu import Document
from ragu.utils.ragu_utils import read_text_from_files

# Structured content for Markdown chunkers (tables, formulas, images).
document = Document.from_mineru("data/parsed/reports/q1")

# Plain Markdown for a text-based graph construction pipeline.
documents = read_text_from_files("data/parsed", file_extensions={".md"})
await knowledge_graph.build_from_docs(documents)
```

Reading these files does not require the MinerU SDK. See
[ragu/chunker/README.md](../../ragu/chunker/README.md) for Markdown chunkers.
For conversion from a notebook, see
[document_convert2md_example.ipynb](../../examples/preprocessing/document_convert2md_example.ipynb).

## Server

Both client and server must use MinerU 4.2.3. Servers running 4.0.x use a
different API and require a separate upgrade before using this tool.
Installing the CLI does not upgrade the server.

SDK 4.2.3 removed `include_model_output`: `save()` writes `middle_json.json`,
Markdown, structured JSON, and images. It no longer produces the separate
`model_output.json` file used in 4.0.x.

The Docker configurations in this directory pin MinerU 4.2.3. Building the images
downloads models; PDFs and images require resources appropriate for the selected
backend. Office, HTML, and CSV files are parsed natively.

CPU / llama.cpp:

```bash
docker build -t mineru:4.2.3-light tools/preprocess/docker/easy
docker compose -f tools/preprocess/docker/easy/compose.yml up -d
```

NVIDIA GPU / vLLM:

```bash
docker build -t mineru:4.2.3 tools/preprocess/docker/heavy
docker compose -f tools/preprocess/docker/heavy/compose.yml up -d
```

For an alternative using `mineru-kit vlm-server`, see
[heavy/official-compose.yml](docker/heavy/official-compose.yml).
Adjust `device_ids`, `--gpu-memory-utilization`, and `--max-num-seqs` for your
hardware. The CPU and GPU configurations use the same ports, so run one at a time.

The API is available at `http://127.0.0.1:8000` and the Web UI at
`http://127.0.0.1:7860`. To check the server version:

```bash
curl http://127.0.0.1:8000/v1/health
```

## Development

```bash
cd tools/preprocess
uv sync --python 3.12 --locked --extra test
uv run --locked --extra test pytest
```

The tests cover the CLI, error handling, directory layout, and real local
HTML/CSV parsing through the SDK without downloading models. They do not require
an API server.
