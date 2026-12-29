
"""embedding_generator.py

Generates vector embeddings for document chunks in the Document
GraphRAG pipeline.

This module's sole responsibility is reading chunk data produced by
``text_chunker.py`` from ``data/chunks/*.json``, generating dense
vector embeddings for every chunk using a SentenceTransformer model,
and persisting the results as NumPy ``.npy`` arrays plus accompanying
JSON metadata under ``data/embeddings/``. It performs no knowledge
graph construction — that responsibility belongs to a later pipeline
stage.
"""

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


def _configure_logging() -> logging.Logger:
    """Configures and returns the module-level logger.

    Sets up a stream handler writing to stdout with a timestamped,
    leveled log format. Safe to call multiple times; handlers are only
    added once per logger instance.

    Returns:
        A configured ``logging.Logger`` named after this module.
    """
    logger = logging.getLogger("document_graphrag.embedding_generator")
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


class ChunkFileNotFoundError(Exception):
    """Raised when the chunks directory or a specific chunk file is missing.

    This indicates that ``data/chunks/`` does not exist, contains no
    ``.json`` files, or that a specific requested chunk file could not
    be found.
    """


class ChunkFileFormatError(Exception):
    """Raised when a chunk JSON file is malformed or has an unexpected shape.

    This indicates that the file could not be parsed as JSON, or that
    it does not contain the expected ``document_name``/``chunks``
    structure produced by ``text_chunker.py``.
    """


class EmbeddingModelError(Exception):
    """Raised when the embedding model cannot be loaded or fails to run.

    This wraps any error encountered while initializing the underlying
    ``SentenceTransformer`` model or while encoding chunk text into
    embeddings.
    """


class EmbeddingSaveError(Exception):
    """Raised when embeddings or their metadata cannot be persisted to disk.

    This indicates a failure to create the embeddings-output directory,
    or to write the ``.npy`` array or JSON metadata file.
    """


@dataclass(frozen=True)
class ChunkEmbeddingMetadata:
    """Metadata describing where a single chunk's vector lives.

    Attributes:
        chunk_id: The identifier of the source chunk, as assigned by
            ``text_chunker.py``.
        row_index: The row index of this chunk's vector within the
            saved embeddings array.
        text_length: The character length of the source chunk's text.
    """

    chunk_id: int
    row_index: int
    text_length: int


class EmbeddingGenerator:
    """Generates and persists chunk embeddings using SentenceTransformer.

    ``EmbeddingGenerator`` reads chunk JSON files (as produced by
    ``text_chunker.py``) from a chunks directory, encodes every chunk's
    text into a dense vector using a ``SentenceTransformer`` model, and
    saves the resulting embedding matrix as a NumPy ``.npy`` file
    alongside a JSON metadata file describing the model used and the
    chunk-to-row mapping. It performs no knowledge graph construction.

    Attributes:
        chunks_dir: Directory containing chunk JSON files.
        embeddings_dir: Directory where embedding ``.npy`` and metadata
            JSON files are saved.
        model_name: Identifier of the SentenceTransformer model used to
            generate embeddings.
    """

    CHUNK_FILE_GLOB: str = "*.json"
    EMBEDDING_SUFFIX: str = ".npy"
    METADATA_SUFFIX: str = ".json"
    METADATA_ENCODING: str = "utf-8"
    DEFAULT_MODEL_NAME: str = "all-MiniLM-L6-v2"

    def __init__(
        self,
        chunks_dir: Path = Path("data/chunks"),
        embeddings_dir: Path = Path("data/embeddings"),
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        """Initializes the EmbeddingGenerator.

        Args:
            chunks_dir: Directory containing chunk JSON files produced
                by ``text_chunker.py``. Defaults to ``data/chunks``.
            embeddings_dir: Directory in which embedding ``.npy`` and
                metadata JSON files are saved. Defaults to
                ``data/embeddings``.
            model_name: Identifier of the SentenceTransformer model to
                use for encoding chunk text.

        Raises:
            EmbeddingModelError: If the underlying SentenceTransformer
                model cannot be loaded.
        """
        self.chunks_dir: Path = chunks_dir
        self.embeddings_dir: Path = embeddings_dir
        self.model_name: str = model_name

        try:
            self._model = SentenceTransformer(model_name)
        except Exception as exc:
            raise EmbeddingModelError(
                f"Failed to load SentenceTransformer model '{model_name}': {exc}"
            ) from exc

    def list_chunk_files(self) -> list[Path]:
        """Locates all chunk JSON files within ``chunks_dir``.

        Returns:
            A sorted list of ``Path`` objects, one per discovered chunk
            JSON file.

        Raises:
            ChunkFileNotFoundError: If ``chunks_dir`` does not exist, is
                not a directory, or contains no ``.json`` files.
        """
        if not self.chunks_dir.exists():
            raise ChunkFileNotFoundError(
                f"Chunks directory '{self.chunks_dir}' does not exist."
            )
        if not self.chunks_dir.is_dir():
            raise ChunkFileNotFoundError(
                f"Chunks path '{self.chunks_dir}' is not a directory."
            )

        try:
            chunk_files = sorted(self.chunks_dir.glob(self.CHUNK_FILE_GLOB))
        except OSError as exc:
            raise ChunkFileNotFoundError(
                f"Failed to list chunk files in '{self.chunks_dir}': {exc}"
            ) from exc

        if not chunk_files:
            raise ChunkFileNotFoundError(
                f"No chunk JSON files found in '{self.chunks_dir}'."
            )

        _LOGGER.info(
            "Discovered %d chunk file(s) in '%s'.",
            len(chunk_files),
            self.chunks_dir,
        )
        return chunk_files

    def load_chunk_file(self, chunk_file_path: Path) -> tuple[str, list[dict]]:
        """Loads and validates a single chunk JSON file.

        Args:
            chunk_file_path: Path to the chunk JSON file to load.

        Returns:
            A tuple of ``(document_name, chunk_records)`` where
            ``document_name`` is the source document's base name and
            ``chunk_records`` is the list of raw chunk dictionaries as
            written by ``text_chunker.py``.

        Raises:
            ChunkFileNotFoundError: If ``chunk_file_path`` does not
                exist or is not a regular file.
            ChunkFileFormatError: If the file cannot be parsed as JSON,
                or does not contain the expected ``document_name`` and
                ``chunks`` fields.
        """
        if not chunk_file_path.exists():
            raise ChunkFileNotFoundError(
                f"Chunk file '{chunk_file_path}' does not exist."
            )
        if not chunk_file_path.is_file():
            raise ChunkFileNotFoundError(
                f"Chunk path '{chunk_file_path}' is not a regular file."
            )

        try:
            raw_content = chunk_file_path.read_text(encoding=self.METADATA_ENCODING)
        except OSError as exc:
            raise ChunkFileFormatError(
                f"Failed to read chunk file '{chunk_file_path}': {exc}"
            ) from exc

        try:
            payload = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            raise ChunkFileFormatError(
                f"Failed to parse chunk file '{chunk_file_path}' as JSON: {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise ChunkFileFormatError(
                f"Chunk file '{chunk_file_path}' does not contain a JSON object."
            )

        document_name = payload.get("document_name")
        chunk_records = payload.get("chunks")

        if not isinstance(document_name, str) or not document_name:
            raise ChunkFileFormatError(
                f"Chunk file '{chunk_file_path}' is missing a valid "
                f"'document_name' field."
            )
        if not isinstance(chunk_records, list) or not chunk_records:
            raise ChunkFileFormatError(
                f"Chunk file '{chunk_file_path}' is missing a valid, "
                f"non-empty 'chunks' list."
            )

        return document_name, chunk_records

    def generate_embeddings(
        self, chunk_records: list[dict]
    ) -> tuple[np.ndarray, list[ChunkEmbeddingMetadata]]:
        """Generates embeddings for every chunk of a document.

        Args:
            chunk_records: The raw chunk dictionaries loaded from a
                chunk JSON file, each expected to contain ``chunk_id``
                and ``text`` fields.

        Returns:
            A tuple ``(embeddings, metadata)`` where ``embeddings`` is a
            2-D ``numpy.ndarray`` of shape ``(num_chunks, vector_dim)``
            and ``metadata`` is a list of ``ChunkEmbeddingMetadata``
            instances mapping each row back to its source chunk.

        Raises:
            ChunkFileFormatError: If a chunk record is missing a valid
                ``chunk_id`` or ``text`` field.
            EmbeddingModelError: If encoding fails.
        """
        chunk_ids: list[int] = []
        chunk_texts: list[str] = []

        for chunk_record in chunk_records:
            chunk_id = chunk_record.get("chunk_id")
            chunk_text = chunk_record.get("text")

            if not isinstance(chunk_id, int):
                raise ChunkFileFormatError(
                    f"Chunk record is missing a valid integer 'chunk_id': "
                    f"{chunk_record!r}"
                )
            if not isinstance(chunk_text, str) or not chunk_text.strip():
                raise ChunkFileFormatError(
                    f"Chunk record {chunk_id} is missing valid, non-empty "
                    f"'text' content."
                )

            chunk_ids.append(chunk_id)
            chunk_texts.append(chunk_text)

        try:
            embeddings = self._model.encode(
                chunk_texts,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingModelError(f"Embedding generation failed: {exc}") from exc

        embeddings = np.asarray(embeddings, dtype=np.float32)

        metadata = [
            ChunkEmbeddingMetadata(
                chunk_id=chunk_id,
                row_index=row_index,
                text_length=len(chunk_text),
            )
            for row_index, (chunk_id, chunk_text) in enumerate(
                zip(chunk_ids, chunk_texts)
            )
        ]

        _LOGGER.info(
            "Generated embeddings for %d chunk(s), vector dimension %d.",
            embeddings.shape[0],
            embeddings.shape[1] if embeddings.ndim == 2 else 0,
        )
        return embeddings, metadata

    def save_embeddings(
        self,
        document_name: str,
        embeddings: np.ndarray,
        metadata: list[ChunkEmbeddingMetadata],
    ) -> tuple[Path, Path]:
        """Saves an embedding matrix and its metadata to disk.

        Creates ``embeddings_dir`` if it does not already exist, then
        writes ``embeddings`` to ``<document_name>.npy`` and a JSON
        metadata file to ``<document_name>.json`` inside that
        directory.

        Args:
            document_name: Base name (without extension) used to derive
                the output filenames, matching the source chunk file's
                document name.
            embeddings: The 2-D embedding matrix to save.
            metadata: The per-chunk metadata describing the embedding
                matrix's rows.

        Returns:
            A tuple ``(embeddings_path, metadata_path)`` of the written
            output files.

        Raises:
            EmbeddingSaveError: If the embeddings directory cannot be
                created, the embedding array cannot be written, the
                metadata cannot be serialized, or the metadata file
                cannot be written.
        """
        try:
            self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise EmbeddingSaveError(
                f"Failed to create embeddings directory "
                f"'{self.embeddings_dir}': {exc}"
            ) from exc

        embeddings_path = self.embeddings_dir / f"{document_name}{self.EMBEDDING_SUFFIX}"
        metadata_path = self.embeddings_dir / f"{document_name}{self.METADATA_SUFFIX}"

        try:
            np.save(embeddings_path, embeddings)
        except OSError as exc:
            raise EmbeddingSaveError(
                f"Failed to write embeddings file '{embeddings_path}': {exc}"
            ) from exc

        metadata_payload = {
            "document_name": document_name,
            "model_name": self.model_name,
            "vector_dimension": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
            "chunk_count": int(embeddings.shape[0]),
            "embeddings_file": embeddings_path.name,
            "chunks": [
                {
                    "chunk_id": entry.chunk_id,
                    "row_index": entry.row_index,
                    "text_length": entry.text_length,
                }
                for entry in metadata
            ],
        }

        try:
            serialized_metadata = json.dumps(
                metadata_payload, ensure_ascii=False, indent=2
            )
        except (TypeError, ValueError) as exc:
            raise EmbeddingSaveError(
                f"Failed to serialize metadata for '{document_name}': {exc}"
            ) from exc

        try:
            metadata_path.write_text(
                serialized_metadata, encoding=self.METADATA_ENCODING
            )
        except OSError as exc:
            raise EmbeddingSaveError(
                f"Failed to write metadata file '{metadata_path}': {exc}"
            ) from exc

        _LOGGER.info(
            "Saved embeddings for %d chunk(s) of '%s' to '%s' (metadata: '%s').",
            embeddings.shape[0],
            document_name,
            embeddings_path,
            metadata_path,
        )
        return embeddings_path, metadata_path

    def process_chunk_file(self, chunk_file_path: Path) -> tuple[Path, Path]:
        """Runs the full embedding pipeline for one chunk file.

        Loads the chunk file, generates embeddings for every chunk it
        contains, and saves the results as ``.npy`` plus JSON metadata
        in ``embeddings_dir``.

        Args:
            chunk_file_path: Path to the chunk JSON file to process.

        Returns:
            A tuple ``(embeddings_path, metadata_path)`` of the written
            output files.

        Raises:
            ChunkFileNotFoundError: If the chunk file does not exist.
            ChunkFileFormatError: If the chunk file is malformed.
            EmbeddingModelError: If embedding generation fails.
            EmbeddingSaveError: If the results cannot be saved.
        """
        document_name, chunk_records = self.load_chunk_file(chunk_file_path)
        embeddings, metadata = self.generate_embeddings(chunk_records)
        return self.save_embeddings(document_name, embeddings, metadata)

    def process_all_chunks(self) -> list[tuple[Path, Path]]:
        """Runs embedding generation for every chunk file in ``chunks_dir``.

        Returns:
            A list of ``(embeddings_path, metadata_path)`` tuples, one
            per processed chunk file, in the same order as the
            discovered chunk files.

        Raises:
            ChunkFileNotFoundError: If no chunk files are found.
            ChunkFileFormatError: If any chunk file is malformed.
            EmbeddingModelError: If embedding generation fails for any
                chunk file.
            EmbeddingSaveError: If any result cannot be saved.
        """
        chunk_files = self.list_chunk_files()
        output_paths: list[tuple[Path, Path]] = []

        for chunk_file_path in chunk_files:
            output_paths.append(self.process_chunk_file(chunk_file_path))

        _LOGGER.info(
            "Completed embedding generation for %d document(s).",
            len(output_paths),
        )
        return output_paths


def main() -> int:
    """Entry point for manually testing embedding generation.

    Runs embedding generation over every chunk JSON file found in the
    default ``data/chunks`` directory and saves results to the default
    ``data/embeddings`` directory.

    Returns:
        Process exit code: ``0`` on success, ``1`` on failure.
    """
    try:
        generator = EmbeddingGenerator()
        output_paths = generator.process_all_chunks()
    except (
        ChunkFileNotFoundError,
        ChunkFileFormatError,
        EmbeddingModelError,
        EmbeddingSaveError,
    ) as exc:
        _LOGGER.error("Embedding generation failed: %s", exc)
        return 1

    _LOGGER.info(
        "Embedding generation succeeded for %d document(s): %s",
        len(output_paths),
        ", ".join(f"{emb.name}/{meta.name}" for emb, meta in output_paths),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
