
"""faiss_index_builder.py

Builds a FAISS vector index from chunk embeddings for the Document
GraphRAG pipeline.

This module's sole responsibility is reading ``.npy`` embedding files
(as produced by ``embedding_generator.py``) from ``data/embeddings/``,
combining them into a single ``faiss.IndexFlatL2`` index, and
persisting that index plus accompanying JSON metadata under
``data/faiss/``. It performs no chunking, embedding generation, or
knowledge graph construction — those responsibilities belong to other
pipeline stages.
"""

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np


def _configure_logging() -> logging.Logger:
    """Configures and returns the module-level logger.

    Sets up a stream handler writing to stdout with a timestamped,
    leveled log format. Safe to call multiple times; handlers are only
    added once per logger instance.

    Returns:
        A configured ``logging.Logger`` named after this module.
    """
    logger = logging.getLogger("document_graphrag.faiss_index_builder")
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


class EmbeddingFileNotFoundError(Exception):
    """Raised when the embeddings directory or its ``.npy`` files are missing.

    This indicates that ``data/embeddings/`` does not exist, or that it
    contains no ``.npy`` embedding files to index.
    """


class EmbeddingFileFormatError(Exception):
    """Raised when an embedding ``.npy`` file is malformed or inconsistent.

    This indicates that a file could not be loaded as a NumPy array,
    that it has an unexpected shape, or that its vector dimension is
    inconsistent with other embedding files being indexed together.
    """


class FAISSIndexBuildError(Exception):
    """Raised when the FAISS index cannot be constructed.

    This wraps any error encountered while creating or populating the
    underlying ``faiss.IndexFlatL2`` index.
    """


class FAISSIndexSaveError(Exception):
    """Raised when the FAISS index or its metadata cannot be persisted.

    This indicates a failure to create the FAISS-output directory, to
    write the index file, or to write the metadata JSON file.
    """


@dataclass(frozen=True)
class DocumentVectorRange:
    """The row range within the combined index owned by one document.

    Attributes:
        document_name: The base name of the source document, matching
            the embedding file's filename stem.
        start_row: The first row index (inclusive) in the combined
            FAISS index belonging to this document.
        end_row: The last row index (exclusive) in the combined FAISS
            index belonging to this document.
        vector_count: The number of vectors contributed by this
            document.
    """

    document_name: str
    start_row: int
    end_row: int
    vector_count: int


class FAISSIndexBuilder:
    """Builds a FAISS ``IndexFlatL2`` index from saved chunk embeddings.

    ``FAISSIndexBuilder`` reads every ``.npy`` embedding file in an
    embeddings directory, concatenates them (in a deterministic, sorted
    order) into a single matrix, builds a flat L2 FAISS index over that
    matrix, and saves both the index and a JSON metadata file
    describing which row ranges belong to which source document. It
    performs no embedding generation or knowledge graph construction.

    Attributes:
        embeddings_dir: Directory containing ``.npy`` embedding files.
        faiss_dir: Directory where the FAISS index and metadata are
            saved.
        index_filename: Filename used for the saved FAISS index file.
        metadata_filename: Filename used for the saved metadata JSON
            file.
    """

    EMBEDDING_FILE_GLOB: str = "*.npy"
    METADATA_ENCODING: str = "utf-8"
    DEFAULT_INDEX_FILENAME: str = "index.faiss"
    DEFAULT_METADATA_FILENAME: str = "metadata.json"

    def __init__(
        self,
        embeddings_dir: Path = Path("data/embeddings"),
        faiss_dir: Path = Path("data/faiss"),
        index_filename: str = DEFAULT_INDEX_FILENAME,
        metadata_filename: str = DEFAULT_METADATA_FILENAME,
    ) -> None:
        """Initializes the FAISSIndexBuilder.

        Args:
            embeddings_dir: Directory containing ``.npy`` embedding
                files produced by ``embedding_generator.py``. Defaults
                to ``data/embeddings``.
            faiss_dir: Directory in which the FAISS index and metadata
                JSON are saved. Defaults to ``data/faiss``.
            index_filename: Filename to use for the saved FAISS index.
            metadata_filename: Filename to use for the saved metadata
                JSON file.
        """
        self.embeddings_dir: Path = embeddings_dir
        self.faiss_dir: Path = faiss_dir
        self.index_filename: str = index_filename
        self.metadata_filename: str = metadata_filename

    def list_embedding_files(self) -> list[Path]:
        """Locates all ``.npy`` embedding files within ``embeddings_dir``.

        Returns:
            A sorted list of ``Path`` objects, one per discovered
            embedding file.

        Raises:
            EmbeddingFileNotFoundError: If ``embeddings_dir`` does not
                exist, is not a directory, or contains no ``.npy``
                files.
        """
        if not self.embeddings_dir.exists():
            raise EmbeddingFileNotFoundError(
                f"Embeddings directory '{self.embeddings_dir}' does not exist."
            )
        if not self.embeddings_dir.is_dir():
            raise EmbeddingFileNotFoundError(
                f"Embeddings path '{self.embeddings_dir}' is not a directory."
            )

        try:
            embedding_files = sorted(
                self.embeddings_dir.glob(self.EMBEDDING_FILE_GLOB)
            )
        except OSError as exc:
            raise EmbeddingFileNotFoundError(
                f"Failed to list embedding files in '{self.embeddings_dir}': {exc}"
            ) from exc

        if not embedding_files:
            raise EmbeddingFileNotFoundError(
                f"No '.npy' embedding files found in '{self.embeddings_dir}'."
            )

        _LOGGER.info(
            "Discovered %d embedding file(s) in '%s'.",
            len(embedding_files),
            self.embeddings_dir,
        )
        return embedding_files

    def load_embeddings(
        self, embedding_files: list[Path]
    ) -> tuple[np.ndarray, list[DocumentVectorRange]]:
        """Loads and concatenates embedding matrices from disk.

        Args:
            embedding_files: The list of ``.npy`` file paths to load,
                typically obtained from ``list_embedding_files``.

        Returns:
            A tuple ``(combined_embeddings, vector_ranges)`` where
            ``combined_embeddings`` is a single 2-D ``numpy.ndarray``
            stacking every file's vectors in order, and
            ``vector_ranges`` describes which rows belong to which
            source document.

        Raises:
            EmbeddingFileFormatError: If a file cannot be loaded as a
                NumPy array, is not 2-dimensional, or has a vector
                dimension inconsistent with previously loaded files.
        """
        matrices: list[np.ndarray] = []
        vector_ranges: list[DocumentVectorRange] = []
        expected_dimension: int | None = None
        current_row = 0

        for embedding_file in embedding_files:
            try:
                matrix = np.load(embedding_file)
            except (OSError, ValueError) as exc:
                raise EmbeddingFileFormatError(
                    f"Failed to load embedding file '{embedding_file}': {exc}"
                ) from exc

            if matrix.ndim != 2:
                raise EmbeddingFileFormatError(
                    f"Embedding file '{embedding_file}' must be a 2-D array, "
                    f"got shape {matrix.shape}."
                )

            if expected_dimension is None:
                expected_dimension = matrix.shape[1]
            elif matrix.shape[1] != expected_dimension:
                raise EmbeddingFileFormatError(
                    f"Embedding file '{embedding_file}' has vector dimension "
                    f"{matrix.shape[1]}, expected {expected_dimension}."
                )

            matrix = matrix.astype(np.float32, copy=False)
            matrices.append(matrix)

            vector_count = matrix.shape[0]
            vector_ranges.append(
                DocumentVectorRange(
                    document_name=embedding_file.stem,
                    start_row=current_row,
                    end_row=current_row + vector_count,
                    vector_count=vector_count,
                )
            )
            current_row += vector_count

        combined_embeddings = np.vstack(matrices)

        _LOGGER.info(
            "Loaded %d embedding file(s): %d total vector(s) of dimension %d.",
            len(embedding_files),
            combined_embeddings.shape[0],
            combined_embeddings.shape[1],
        )
        return combined_embeddings, vector_ranges

    def build_index(self, embeddings: np.ndarray) -> faiss.IndexFlatL2:
        """Builds a flat L2 FAISS index from an embedding matrix.

        Args:
            embeddings: A 2-D array of shape ``(num_vectors, dimension)``
                containing the vectors to index.

        Returns:
            A populated ``faiss.IndexFlatL2`` instance.

        Raises:
            FAISSIndexBuildError: If ``embeddings`` is empty, not
                2-dimensional, or if index construction/population
                fails.
        """
        if embeddings.ndim != 2:
            raise FAISSIndexBuildError(
                f"Expected a 2-D embeddings array, got shape {embeddings.shape}."
            )
        if embeddings.shape[0] == 0:
            raise FAISSIndexBuildError("Cannot build a FAISS index from zero vectors.")

        vector_dimension = embeddings.shape[1]

        try:
            index = faiss.IndexFlatL2(vector_dimension)
            index.add(embeddings.astype(np.float32, copy=False))
        except Exception as exc:
            raise FAISSIndexBuildError(f"Failed to build FAISS index: {exc}") from exc

        _LOGGER.info(
            "Built FAISS IndexFlatL2 with %d vector(s) of dimension %d.",
            index.ntotal,
            vector_dimension,
        )
        return index

    def save_index(
        self,
        index: faiss.IndexFlatL2,
        vector_ranges: list[DocumentVectorRange],
    ) -> tuple[Path, Path]:
        """Saves a FAISS index and its metadata to disk.

        Creates ``faiss_dir`` if it does not already exist, then writes
        the index to ``index_filename`` and a JSON metadata file
        describing document-to-row mappings to ``metadata_filename``,
        both inside that directory.

        Args:
            index: The populated FAISS index to save.
            vector_ranges: Per-document row-range metadata describing
                the index's contents.

        Returns:
            A tuple ``(index_path, metadata_path)`` of the written
            output files.

        Raises:
            FAISSIndexSaveError: If the FAISS directory cannot be
                created, the index cannot be written, the metadata
                cannot be serialized, or the metadata file cannot be
                written.
        """
        try:
            self.faiss_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise FAISSIndexSaveError(
                f"Failed to create FAISS directory '{self.faiss_dir}': {exc}"
            ) from exc

        index_path = self.faiss_dir / self.index_filename
        metadata_path = self.faiss_dir / self.metadata_filename

        try:
            faiss.write_index(index, str(index_path))
        except Exception as exc:
            raise FAISSIndexSaveError(
                f"Failed to write FAISS index file '{index_path}': {exc}"
            ) from exc

        metadata_payload = {
            "index_filename": self.index_filename,
            "total_vector_count": int(index.ntotal),
            "vector_dimension": int(index.d),
            "documents": [
                {
                    "document_name": entry.document_name,
                    "start_row": entry.start_row,
                    "end_row": entry.end_row,
                    "vector_count": entry.vector_count,
                }
                for entry in vector_ranges
            ],
        }

        try:
            serialized_metadata = json.dumps(
                metadata_payload, ensure_ascii=False, indent=2
            )
        except (TypeError, ValueError) as exc:
            raise FAISSIndexSaveError(
                f"Failed to serialize FAISS index metadata: {exc}"
            ) from exc

        try:
            metadata_path.write_text(
                serialized_metadata, encoding=self.METADATA_ENCODING
            )
        except OSError as exc:
            raise FAISSIndexSaveError(
                f"Failed to write metadata file '{metadata_path}': {exc}"
            ) from exc

        _LOGGER.info(
            "Saved FAISS index (%d vectors) to '%s' with metadata '%s'.",
            index.ntotal,
            index_path,
            metadata_path,
        )
        return index_path, metadata_path

    def build_and_save(self) -> tuple[Path, Path]:
        """Runs the full index-building pipeline end to end.

        Discovers embedding files, loads and concatenates them, builds
        a FAISS ``IndexFlatL2`` index, and saves the index plus its
        metadata to ``faiss_dir``.

        Returns:
            A tuple ``(index_path, metadata_path)`` of the written
            output files.

        Raises:
            EmbeddingFileNotFoundError: If no embedding files are
                found.
            EmbeddingFileFormatError: If any embedding file is
                malformed or inconsistent.
            FAISSIndexBuildError: If index construction fails.
            FAISSIndexSaveError: If the results cannot be saved.
        """
        embedding_files = self.list_embedding_files()
        embeddings, vector_ranges = self.load_embeddings(embedding_files)
        index = self.build_index(embeddings)
        return self.save_index(index, vector_ranges)


def main() -> int:
    """Entry point for manually testing FAISS index building.

    Builds a FAISS index from every ``.npy`` file found in the default
    ``data/embeddings`` directory and saves it to the default
    ``data/faiss`` directory.

    Returns:
        Process exit code: ``0`` on success, ``1`` on failure.
    """
    try:
        builder = FAISSIndexBuilder()
        index_path, metadata_path = builder.build_and_save()
    except (
        EmbeddingFileNotFoundError,
        EmbeddingFileFormatError,
        FAISSIndexBuildError,
        FAISSIndexSaveError,
    ) as exc:
        _LOGGER.error("FAISS index build failed: %s", exc)
        return 1

    _LOGGER.info(
        "FAISS index build succeeded: index='%s', metadata='%s'.",
        index_path,
        metadata_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
