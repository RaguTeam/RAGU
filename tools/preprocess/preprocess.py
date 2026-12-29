"""Convert a directory of documents through a MinerU API server."""

import argparse
from collections.abc import Collection, Sequence
from pathlib import Path

from loguru import logger
from mineru.parser import MinerUApiParser
from mineru.parser.writer import FileBasedDataWriter
from tqdm import tqdm


MINERU_SUPPORTED_EXTENSIONS = frozenset({
    ".pdf",
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".jp2",
    ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx", ".rtf",
    ".odt", ".ods", ".odp", ".epub", ".ofd",
    ".html", ".htm", ".shtml", ".mhtml", ".mht",
    ".csv", ".tsv",
})


def parse_from_folder(
    client: MinerUApiParser,
    folder: str | Path,
    result_folder: str | Path,
    file_extensions: Collection[str] | None = None,
) -> tuple[int, int]:
    """Convert matching files while preserving their relative directory layout.

    :param client: Configured MinerU parser.
    :param folder: Input directory.
    :param result_folder: Output directory outside the input tree.
    :param file_extensions: Extensions to include, or all supported extensions.
    :return: Numbers of successfully converted and failed files.
    """
    data = Path(folder).resolve()
    result = Path(result_folder).resolve()
    if not data.is_dir():
        raise ValueError(f"Input directory does not exist: {data}")
    if result == data or data in result.parents:
        raise ValueError("Output directory must be outside the input directory")
    if result.exists() and not result.is_dir():
        raise ValueError(f"Output path is not a directory: {result}")

    extensions = (
        MINERU_SUPPORTED_EXTENSIONS
        if file_extensions is None
        else {"." + ext.lower().lstrip(".") for ext in file_extensions}
    )
    unsupported = extensions - MINERU_SUPPORTED_EXTENSIONS
    if unsupported:
        raise ValueError(f"Unsupported extensions: {', '.join(sorted(unsupported))}")
    files = [f for f in sorted(data.rglob("*")) if f.is_file() and f.suffix.lower() in extensions]
    destinations: set[Path] = set()
    for file in files:
        destination = file.relative_to(data).with_suffix("")
        if destination in destinations:
            raise ValueError(f"Multiple documents share the same output path: {destination}")
        destinations.add(destination)

    succeeded = 0
    failed = 0
    for file in tqdm(files, desc="Converting", unit="file"):
        out = result / file.relative_to(data).with_suffix("")
        try:
            parsed = client.parse(str(file))
            out.mkdir(parents=True, exist_ok=True)
            parsed.save(FileBasedDataWriter(str(out)))
        except Exception as error:
            failed += 1
            logger.error("Failed to process {}: {}", file, error)
        else:
            succeeded += 1
    logger.info("Successfully processed: {}; failed: {}", succeeded, failed)
    if not files:
        logger.warning("No files with the selected extensions found in the input directory")
    return succeeded, failed


def main(argv: Sequence[str] | None = None) -> int:
    """Run the standalone converter.

    :param argv: Command arguments, or the process arguments by default.
    :return: Zero on success, one on conversion failure, two on invalid input.
    """
    parser = argparse.ArgumentParser(description="Convert documents through the MinerU API")
    parser.add_argument("--input", type=Path, required=True, help="Input document directory")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="MinerU 4.2.3 server URL")
    parser.add_argument("--tier", choices=("flash", "basic", "standard", "advanced"), default="standard")
    parser.add_argument("--extensions", nargs="+", help="File extensions, for example pdf .DOCX")
    args = parser.parse_args(argv)
    try:
        client = MinerUApiParser(
            api_url=args.api_url,
            tier=args.tier,
            include_images=True,
        )
        _, failed = parse_from_folder(client, args.input, args.output, args.extensions)
    except ValueError as error:
        parser.error(str(error))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
