
"""text_chunker.py

Splits cleaned text into overlapping chunks for the Document GraphRAG
pipeline.

This module's sole responsibility is dividing cleaned text (typically
produced by ``text_cleaner.py``) into overlapping, fixed-size chunks
and persisting them as JSON under ``data/chunks/``. It performs no
embedding generation, keyword extraction, or graph construction —
those responsibilities belong to later pipeline stages.
"""

import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


def _configure_logging() -> logging.Logger:
    """Configures and returns the module-level logger.

    Sets up a stream handler writing to stdout with a timestamped,
    leveled log format. Safe to call multiple times; handlers are only
    added once per logger instance.

    Returns:
        A configured ``logging.Logger`` named after this module.
    """
    logger = logging.getLogger("document_graphrag.text_chunker")
    logger.setLevel(logging.DEBUG)

    if not logger.handlers:
        handler = logging.StreamHandler(stream=sys.stdout)
        handler.setLevel(logging.DEBUG)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False

    return logger


_LOGGER = _configure_logging()


class TextChunkingError(Exception):
    """Raised when input text cannot be chunked.

    This indicates invalid input (e.g. not a string) or an invalid
    chunking configuration (e.g. non-positive chunk size, or overlap
    greater than or equal to chunk size).
    """


class ChunkSaveError(Exception):
    """Raised when chunks cannot be persisted to disk.

    This indicates a failure to create the chunks-output directory or
    to write the chunk data to its destination JSON file.
    """


@dataclass(frozen=True)
class TextChunk:
    """A single overlapping segment of a larger text.

    Attributes:
        chunk_id: Zero-based index of this chunk within its parent
            document's chunk sequence.
        text: The chunk's text content.
        start_offset: The character offset (inclusive) of this chunk's
            start within the original text.
        end_offset: The character offset (exclusive) of this chunk's
            end within the original text.
    """

    chunk_id: int
    text: str
    start_offset: int
    end_offset: int


class TextChunker:
    """Splits text into overlapping, fixed-size chunks.

    ``TextChunker`` divides a string of cleaned text into a sequence of
    ``TextChunk`` instances of at most ``chunk_size`` characters each,
    with ``chunk_overlap`` characters of overlap between consecutive
    chunks. It also supports saving the resulting chunks as JSON under
    a configured chunks directory. It performs no embedding generation,
    keyword extraction, or graph-related processing.

    Attributes:
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of characters of overlap between
            consecutive chunks.
        chunks_dir: Directory where chunk JSON files are saved.
    """

    OUTPUT_SUFFIX: str = ".json"
    OUTPUT_ENCODING: str = "utf-8"

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        chunks_dir: Path = Path("data/chunks"),
    ) -> None:
        """Initializes the TextChunker.

        Args:
            chunk_size: Maximum number of characters per chunk. Must be
                positive.
            chunk_overlap: Number of characters of overlap between
                consecutive chunks. Must be non-negative and strictly
                smaller than ``chunk_size``.
            chunks_dir: Directory in which chunk JSON files are saved.
                Defaults to ``data/chunks`` relative to the current
                working directory.

        Raises:
            TextChunkingError: If ``chunk_size`` is not positive, if
                ``chunk_overlap`` is negative, or if ``chunk_overlap``
                is greater than or equal to ``chunk_size``.
        """
        if chunk_size <= 0:
            raise TextChunkingError(
                f"chunk_size must be positive, got {chunk_size}."
            )
        if chunk_overlap < 0:
            raise TextChunkingError(
                f"chunk_overlap must be non-negative, got {chunk_overlap}."
            )
        if chunk_overlap >= chunk_size:
            raise TextChunkingError(
                f"chunk_overlap ({chunk_overlap}) must be smaller than "
                f"chunk_size ({chunk_size})."
            )

        self.chunk_size: int = chunk_size
        self.chunk_overlap: int = chunk_overlap
        self.chunks_dir: Path = chunks_dir

    def chunk_text(self, text: str) -> list[TextChunk]:
        """Splits text into overlapping chunks.

        The text is divided into consecutive windows of at most
        ``chunk_size`` characters, advancing by
        ``chunk_size - chunk_overlap`` characters between windows so
        that consecutive chunks share ``chunk_overlap`` characters of
        content.

        Args:
            text: The cleaned text to split into chunks.

        Returns:
            A list of ``TextChunk`` instances covering the entire input
            text, in order.

        Raises:
            TextChunkingError: If ``text`` is not a string, or if
                ``text`` is empty or whitespace-only.
        """
        if not isinstance(text, str):
            raise TextChunkingError(
                f"Expected a string for 'text', got {type(text).__name__}."
            )
        if not text.strip():
            raise TextChunkingError("Cannot chunk empty or whitespace-only text.")

        step_size = self.chunk_size - self.chunk_overlap
        text_length = len(text)

        chunks: list[TextChunk] = []
        chunk_id = 0
        start_offset = 0

        while start_offset < text_length:
            end_offset = min(start_offset + self.chunk_size, text_length)
            chunk_text_value = text[start_offset:end_offset]

            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=chunk_text_value,
                    start_offset=start_offset,
                    end_offset=end_offset,
                )
            )

            chunk_id += 1
            if end_offset >= text_length:
                break
            start_offset += step_size

        _LOGGER.info(
            "Split text of %d character(s) into %d chunk(s) "
            "(chunk_size=%d, chunk_overlap=%d).",
            text_length,
            len(chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunks

    def save_chunks(self, document_name: str, chunks: list[TextChunk]) -> Path:
        """Saves a list of chunks as a JSON file.

        Creates ``chunks_dir`` if it does not already exist, then writes
        ``chunks`` to a file named ``<document_name>.json`` inside that
        directory.

        Args:
            document_name: Base name (without extension) used to derive
                the output filename, typically the source document's
                filename stem.
            chunks: The list of ``TextChunk`` instances to save.

        Returns:
            The ``Path`` of the written output file.

        Raises:
            ChunkSaveError: If the chunks directory cannot be created,
                the chunk data cannot be serialized, or the output file
                cannot be written.
        """
        try:
            self.chunks_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ChunkSaveError(
                f"Failed to create chunks directory '{self.chunks_dir}': {exc}"
            ) from exc

        output_path = self.chunks_dir / f"{document_name}{self.OUTPUT_SUFFIX}"
        payload = {
            "document_name": document_name,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "chunk_count": len(chunks),
            "chunks": [asdict(chunk) for chunk in chunks],
        }

        try:
            serialized_payload = json.dumps(payload, ensure_ascii=False, indent=2)
        except (TypeError, ValueError) as exc:
            raise ChunkSaveError(
                f"Failed to serialize chunks for '{document_name}': {exc}"
            ) from exc

        try:
            output_path.write_text(serialized_payload, encoding=self.OUTPUT_ENCODING)
        except OSError as exc:
            raise ChunkSaveError(
                f"Failed to write chunk file '{output_path}': {exc}"
            ) from exc

        _LOGGER.info(
            "Saved %d chunk(s) for '%s' to '%s'.",
            len(chunks),
            document_name,
            output_path,
        )
        return output_path


def _run_manual_test(input_path: Path) -> int:
    """Runs a manual chunking test against a single text file.

    Reads ``input_path``, splits its contents into overlapping chunks
    using ``TextChunker``, saves the chunks as JSON under
    ``data/chunks/``, and logs a summary of the result. Intended for ad
    hoc verification when this module is executed directly.

    Args:
        input_path: Path to a UTF-8 encoded text file to chunk.

    Returns:
        Process exit code: ``0`` on success, ``1`` on failure.
    """
    if not input_path.exists():
        _LOGGER.error("Input file '%s' does not exist.", input_path)
        return 1
    if not input_path.is_file():
        _LOGGER.error("Input path '%s' is not a regular file.", input_path)
        return 1

    try:
        text = input_path.read_text(encoding="utf-8")
    except OSError as exc:
        _LOGGER.error("Failed to read '%s': %s", input_path, exc)
        return 1
    except UnicodeDecodeError as exc:
        _LOGGER.error("Failed to decode '%s' as UTF-8: %s", input_path, exc)
        return 1

    chunker = TextChunker()

    try:
        chunks = chunker.chunk_text(text)
        output_path = chunker.save_chunks(input_path.stem, chunks)
    except (TextChunkingError, ChunkSaveError) as exc:
        _LOGGER.error("Chunking failed for '%s': %s", input_path, exc)
        return 1

    _LOGGER.info(
        "Chunking succeeded for '%s': %d chunk(s) saved to '%s'.",
        input_path,
        len(chunks),
        output_path,
    )
    return 0


def main() -> int:
    """Entry point for manually testing text chunking.

    Expects a single command-line argument: the path to a UTF-8 text
    file whose contents should be chunked.

    Returns:
        Process exit code: ``0`` on success, ``1`` on failure or
        invalid usage.
    """
    if len(sys.argv) != 2:
        _LOGGER.error("Usage: python text_chunker.py <path_to_text_file>")
        return 1

    input_path = Path(sys.argv[1])
    return _run_manual_test(input_path)


if __name__ == "__main__":
    sys.exit(main())
