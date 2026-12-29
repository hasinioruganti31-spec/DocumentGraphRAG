
"""retriever.py

Performs semantic retrieval of document chunks for the Document
GraphRAG pipeline.

This module's sole responsibility is embedding a user query with a
SentenceTransformer model, searching a pre-built FAISS index (from
``faiss_index_builder.py``) to find the most similar chunk vectors,
and resolving those vectors back to their original chunk text using
the per-document metadata saved by ``embedding_generator.py`` and the
chunk JSON files saved by ``text_chunker.py``. It performs no LLM
calls and no answer generation — those responsibilities belong to a
later pipeline stage.
"""

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import faiss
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
    logger = logging.getLogger("document_graphrag.retriever")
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


class FAISSIndexNotFoundError(Exception):
    """Raised when the FAISS index or its metadata file is missing.

    This indicates that ``data/faiss/index.faiss`` or
    ``data/faiss/metadata.json`` does not exist on disk.
    """


class FAISSMetadataFormatError(Exception):
    """Raised when the FAISS metadata JSON is malformed.

    This indicates that the file could not be parsed as JSON, or does
    not contain the expected document row-range structure produced by
    ``faiss_index_builder.py``.
    """


class EmbeddingMetadataNotFoundError(Exception):
    """Raised when a document's embedding metadata file is missing.

    This indicates that ``data/embeddings/<document_name>.json`` does
    not exist for a document referenced by the FAISS index metadata.
    """


class EmbeddingMetadataFormatError(Exception):
    """Raised when a document's embedding metadata JSON is malformed.

    This indicates that the file could not be parsed as JSON, or does
    not contain the expected row-to-chunk mapping produced by
    ``embedding_generator.py``.
    """


class ChunkFileNotFoundError(Exception):
    """Raised when a document's chunk JSON file is missing.

    This indicates that ``data/chunks/<document_name>.json`` does not
    exist for a document referenced by the FAISS index metadata.
    """


class ChunkFileFormatError(Exception):
    """Raised when a document's chunk JSON file is malformed.

    This indicates that the file could not be parsed as JSON, or does
    not contain the expected chunk structure produced by
    ``text_chunker.py``.
    """


class QueryEmbeddingError(Exception):
    """Raised when the user query cannot be embedded.

    This indicates an empty/whitespace-only query, or a failure in the
    underlying SentenceTransformer model while encoding the query.
    """


class RetrievalSearchError(Exception):
    """Raised when the FAISS search itself fails.

    This wraps any error encountered while querying the loaded FAISS
    index.
    """


@dataclass(frozen=True)
class DocumentVectorRange:
    """The row range within the combined FAISS index owned by one document.

    Attributes:
        document_name: The base name of the source document.
        start_row: The first row index (inclusive) in the combined
            FAISS index belonging to this document.
        end_row: The last row index (exclusive) in the combined FAISS
            index belonging to this document.
    """

    document_name: str
    start_row: int
    end_row: int


@dataclass(frozen=True)
class RetrievedChunk:
    """A single retrieved chunk with its similarity score.

    Attributes:
        document_name: The name of the source document.
        chunk_id: The identifier of the chunk within its source
            document, as assigned by ``text_chunker.py``.
        text: The chunk's text content.
        score: The similarity score for this chunk relative to the
            query. Derived from the FAISS L2 distance, where a higher
            score indicates greater similarity.
        distance: The raw L2 distance returned by the FAISS index.
    """

    document_name: str
    chunk_id: int
    text: str
    score: float
    distance: float


class Retriever:
    """Retrieves the most relevant document chunks for a query.

    ``Retriever`` loads a pre-built FAISS index and its associated
    metadata, embeds incoming user queries with a SentenceTransformer
    model, searches the index for the nearest chunk vectors, and
    resolves those results back to their original chunk text and
    similarity scores. It performs no LLM calls.

    Attributes:
        faiss_dir: Directory containing the FAISS index and its
            metadata JSON.
        embeddings_dir: Directory containing per-document embedding
            metadata JSON files.
        chunks_dir: Directory containing per-document chunk JSON files.
        model_name: Identifier of the SentenceTransformer model used to
            embed queries.
        index_filename: Filename of the saved FAISS index.
        metadata_filename: Filename of the saved FAISS metadata JSON.
    """

    METADATA_ENCODING: str = "utf-8"
    DEFAULT_INDEX_FILENAME: str = "index.faiss"
    DEFAULT_METADATA_FILENAME: str = "metadata.json"
    DEFAULT_MODEL_NAME: str = "all-MiniLM-L6-v2"
    DEFAULT_TOP_K: int = 5

    def __init__(
        self,
        faiss_dir: Path = Path("data/faiss"),
        embeddings_dir: Path = Path("data/embeddings"),
        chunks_dir: Path = Path("data/chunks"),
        model_name: str = DEFAULT_MODEL_NAME,
        index_filename: str = DEFAULT_INDEX_FILENAME,
        metadata_filename: str = DEFAULT_METADATA_FILENAME,
    ) -> None:
        """Initializes the Retriever and loads the FAISS index.

        Args:
            faiss_dir: Directory containing the FAISS index and its
                metadata JSON. Defaults to ``data/faiss``.
            embeddings_dir: Directory containing per-document embedding
                metadata JSON files. Defaults to ``data/embeddings``.
            chunks_dir: Directory containing per-document chunk JSON
                files. Defaults to ``data/chunks``.
            model_name: Identifier of the SentenceTransformer model
                used to embed queries.
            index_filename: Filename of the saved FAISS index within
                ``faiss_dir``.
            metadata_filename: Filename of the saved FAISS metadata
                JSON within ``faiss_dir``.

        Raises:
            FAISSIndexNotFoundError: If the index or metadata file does
                not exist.
            FAISSMetadataFormatError: If the metadata file is
                malformed.
            QueryEmbeddingError: If the SentenceTransformer model
                cannot be loaded.
        """
        self.faiss_dir: Path = faiss_dir
        self.embeddings_dir: Path = embeddings_dir
        self.chunks_dir: Path = chunks_dir
        self.model_name: str = model_name
        self.index_filename: str = index_filename
        self.metadata_filename: str = metadata_filename

        self._index = self._load_index()
        self._vector_ranges = self._load_index_metadata()

        try:
            self._model = SentenceTransformer(model_name)
        except Exception as exc:
            raise QueryEmbeddingError(
                f"Failed to load SentenceTransformer model '{model_name}': {exc}"
            ) from exc

    def _load_index(self) -> faiss.IndexFlatL2:
        """Loads the FAISS index from disk.

        Returns:
            The loaded FAISS index instance.

        Raises:
            FAISSIndexNotFoundError: If the index file does not exist
                or cannot be read.
        """
        index_path = self.faiss_dir / self.index_filename

        if not index_path.exists():
            raise FAISSIndexNotFoundError(
                f"FAISS index file '{index_path}' does not exist."
            )

        try:
            index = faiss.read_index(str(index_path))
        except Exception as exc:
            raise FAISSIndexNotFoundError(
                f"Failed to read FAISS index file '{index_path}': {exc}"
            ) from exc

        _LOGGER.info(
            "Loaded FAISS index from '%s' (%d vector(s), dimension %d).",
            index_path,
            index.ntotal,
            index.d,
        )
        return index

    def _load_index_metadata(self) -> list[DocumentVectorRange]:
        """Loads the FAISS index metadata describing document row ranges.

        Returns:
            A list of ``DocumentVectorRange`` instances, in the order
            written by ``faiss_index_builder.py``.

        Raises:
            FAISSIndexNotFoundError: If the metadata file does not
                exist.
            FAISSMetadataFormatError: If the metadata file cannot be
                parsed as JSON or has an unexpected structure.
        """
        metadata_path = self.faiss_dir / self.metadata_filename

        if not metadata_path.exists():
            raise FAISSIndexNotFoundError(
                f"FAISS metadata file '{metadata_path}' does not exist."
            )

        try:
            raw_content = metadata_path.read_text(encoding=self.METADATA_ENCODING)
        except OSError as exc:
            raise FAISSMetadataFormatError(
                f"Failed to read FAISS metadata file '{metadata_path}': {exc}"
            ) from exc

        try:
            payload = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            raise FAISSMetadataFormatError(
                f"Failed to parse FAISS metadata file '{metadata_path}' as "
                f"JSON: {exc}"
            ) from exc

        document_entries = payload.get("documents") if isinstance(payload, dict) else None
        if not isinstance(document_entries, list) or not document_entries:
            raise FAISSMetadataFormatError(
                f"FAISS metadata file '{metadata_path}' is missing a valid, "
                f"non-empty 'documents' list."
            )

        vector_ranges: list[DocumentVectorRange] = []
        for entry in document_entries:
            document_name = entry.get("document_name")
            start_row = entry.get("start_row")
            end_row = entry.get("end_row")

            if (
                not isinstance(document_name, str)
                or not document_name
                or not isinstance(start_row, int)
                or not isinstance(end_row, int)
            ):
                raise FAISSMetadataFormatError(
                    f"Malformed document entry in FAISS metadata: {entry!r}"
                )

            vector_ranges.append(
                DocumentVectorRange(
                    document_name=document_name,
                    start_row=start_row,
                    end_row=end_row,
                )
            )

        return vector_ranges

    def _resolve_row(self, global_row_index: int) -> tuple[str, int]:
        """Resolves a global FAISS row index to a document and local row.

        Args:
            global_row_index: The row index within the combined FAISS
                index, as returned by a search.

        Returns:
            A tuple ``(document_name, local_row_index)`` where
            ``local_row_index`` is the row index within that document's
            own embedding matrix.

        Raises:
            RetrievalSearchError: If ``global_row_index`` does not fall
                within any known document's row range.
        """
        for vector_range in self._vector_ranges:
            if vector_range.start_row <= global_row_index < vector_range.end_row:
                return (
                    vector_range.document_name,
                    global_row_index - vector_range.start_row,
                )

        raise RetrievalSearchError(
            f"Global row index {global_row_index} does not belong to any "
            f"known document range."
        )

    def _load_embedding_metadata(self, document_name: str) -> dict[int, int]:
        """Loads the row-to-chunk-id mapping for a single document.

        Args:
            document_name: The document whose embedding metadata should
                be loaded.

        Returns:
            A dictionary mapping local row index to ``chunk_id``.

        Raises:
            EmbeddingMetadataNotFoundError: If the metadata file does
                not exist.
            EmbeddingMetadataFormatError: If the metadata file cannot
                be parsed as JSON or has an unexpected structure.
        """
        metadata_path = self.embeddings_dir / f"{document_name}.json"

        if not metadata_path.exists():
            raise EmbeddingMetadataNotFoundError(
                f"Embedding metadata file '{metadata_path}' does not exist."
            )

        try:
            raw_content = metadata_path.read_text(encoding=self.METADATA_ENCODING)
        except OSError as exc:
            raise EmbeddingMetadataFormatError(
                f"Failed to read embedding metadata file '{metadata_path}': {exc}"
            ) from exc

        try:
            payload = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            raise EmbeddingMetadataFormatError(
                f"Failed to parse embedding metadata file '{metadata_path}' "
                f"as JSON: {exc}"
            ) from exc

        chunk_entries = payload.get("chunks") if isinstance(payload, dict) else None
        if not isinstance(chunk_entries, list) or not chunk_entries:
            raise EmbeddingMetadataFormatError(
                f"Embedding metadata file '{metadata_path}' is missing a "
                f"valid, non-empty 'chunks' list."
            )

        row_to_chunk_id: dict[int, int] = {}
        for entry in chunk_entries:
            row_index = entry.get("row_index")
            chunk_id = entry.get("chunk_id")
            if not isinstance(row_index, int) or not isinstance(chunk_id, int):
                raise EmbeddingMetadataFormatError(
                    f"Malformed chunk entry in embedding metadata "
                    f"'{metadata_path}': {entry!r}"
                )
            row_to_chunk_id[row_index] = chunk_id

        return row_to_chunk_id

    def _load_chunk_text(self, document_name: str, chunk_id: int) -> str:
        """Loads the text of a single chunk from its document's chunk file.

        Args:
            document_name: The document containing the target chunk.
            chunk_id: The identifier of the target chunk.

        Returns:
            The text content of the requested chunk.

        Raises:
            ChunkFileNotFoundError: If the chunk file does not exist.
            ChunkFileFormatError: If the chunk file cannot be parsed as
                JSON, has an unexpected structure, or does not contain
                the requested ``chunk_id``.
        """
        chunk_file_path = self.chunks_dir / f"{document_name}.json"

        if not chunk_file_path.exists():
            raise ChunkFileNotFoundError(
                f"Chunk file '{chunk_file_path}' does not exist."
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

        chunk_entries = payload.get("chunks") if isinstance(payload, dict) else None
        if not isinstance(chunk_entries, list) or not chunk_entries:
            raise ChunkFileFormatError(
                f"Chunk file '{chunk_file_path}' is missing a valid, "
                f"non-empty 'chunks' list."
            )

        for entry in chunk_entries:
            if entry.get("chunk_id") == chunk_id:
                text = entry.get("text")
                if not isinstance(text, str):
                    raise ChunkFileFormatError(
                        f"Chunk {chunk_id} in '{chunk_file_path}' is missing "
                        f"valid 'text' content."
                    )
                return text

        raise ChunkFileFormatError(
            f"Chunk id {chunk_id} not found in chunk file '{chunk_file_path}'."
        )

    def _embed_query(self, query: str) -> np.ndarray:
        """Embeds a user query into a vector using SentenceTransformer.

        Args:
            query: The user's natural-language query.

        Returns:
            A 2-D ``numpy.ndarray`` of shape ``(1, vector_dimension)``
            containing the query embedding.

        Raises:
            QueryEmbeddingError: If ``query`` is empty or
                whitespace-only, or if encoding fails.
        """
        if not query or not query.strip():
            raise QueryEmbeddingError("Cannot embed an empty or whitespace-only query.")

        try:
            query_vector = self._model.encode(
                [query], convert_to_numpy=True, show_progress_bar=False
            )
        except Exception as exc:
            raise QueryEmbeddingError(f"Failed to embed query: {exc}") from exc

        return np.asarray(query_vector, dtype=np.float32)

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
        """Retrieves the top-k most relevant chunks for a query.

        Embeds ``query``, searches the loaded FAISS index for the
        nearest chunk vectors, and resolves each result to its source
        document, chunk text, and a similarity score derived from the
        FAISS L2 distance (``score = 1 / (1 + distance)``, so higher
        scores indicate greater similarity).

        Args:
            query: The user's natural-language query.
            top_k: The number of top results to return. Must be
                positive.

        Returns:
            A list of ``RetrievedChunk`` instances, ordered by
            descending similarity score.

        Raises:
            QueryEmbeddingError: If the query cannot be embedded.
            RetrievalSearchError: If ``top_k`` is not positive, the
                FAISS search fails, or a result row cannot be resolved
                to a known document.
            EmbeddingMetadataNotFoundError: If a resolved document's
                embedding metadata file is missing.
            EmbeddingMetadataFormatError: If a resolved document's
                embedding metadata is malformed.
            ChunkFileNotFoundError: If a resolved document's chunk file
                is missing.
            ChunkFileFormatError: If a resolved document's chunk file
                is malformed.
        """
        if top_k <= 0:
            raise RetrievalSearchError(f"top_k must be positive, got {top_k}.")

        query_vector = self._embed_query(query)

        try:
            distances, row_indices = self._index.search(query_vector, top_k)
        except Exception as exc:
            raise RetrievalSearchError(f"FAISS search failed: {exc}") from exc

        embedding_metadata_cache: dict[str, dict[int, int]] = {}
        results: list[RetrievedChunk] = []

        for distance, global_row_index in zip(distances[0], row_indices[0]):
            if global_row_index < 0:
                continue

            document_name, local_row_index = self._resolve_row(int(global_row_index))

            if document_name not in embedding_metadata_cache:
                embedding_metadata_cache[document_name] = self._load_embedding_metadata(
                    document_name
                )
            row_to_chunk_id = embedding_metadata_cache[document_name]

            if local_row_index not in row_to_chunk_id:
                raise RetrievalSearchError(
                    f"Local row {local_row_index} not found in embedding "
                    f"metadata for document '{document_name}'."
                )
            chunk_id = row_to_chunk_id[local_row_index]

            chunk_text = self._load_chunk_text(document_name, chunk_id)
            distance_value = float(distance)
            score = 1.0 / (1.0 + distance_value)

            results.append(
                RetrievedChunk(
                    document_name=document_name,
                    chunk_id=chunk_id,
                    text=chunk_text,
                    score=score,
                    distance=distance_value,
                )
            )

        _LOGGER.info(
            "Retrieved %d chunk(s) for query of length %d (top_k=%d).",
            len(results),
            len(query),
            top_k,
        )
        return results


def main() -> int:
    """Entry point for manually testing chunk retrieval.

    Expects a single command-line argument: the query text to search
    for. Loads the default FAISS index, embeddings metadata, and chunk
    files, and logs the top-k retrieved chunks with their scores.

    Returns:
        Process exit code: ``0`` on success, ``1`` on failure or
        invalid usage.
    """
    if len(sys.argv) != 2:
        _LOGGER.error("Usage: python retriever.py \"<query text>\"")
        return 1

    query = sys.argv[1]

    try:
        retriever = Retriever()
        results = retriever.retrieve(query, top_k=Retriever.DEFAULT_TOP_K)
    except (
        FAISSIndexNotFoundError,
        FAISSMetadataFormatError,
        EmbeddingMetadataNotFoundError,
        EmbeddingMetadataFormatError,
        ChunkFileNotFoundError,
        ChunkFileFormatError,
        QueryEmbeddingError,
        RetrievalSearchError,
    ) as exc:
        _LOGGER.error("Retrieval failed: %s", exc)
        return 1

    if not results:
        _LOGGER.info("No results found for query: '%s'", query)
        return 0

    for rank, result in enumerate(results, start=1):
        preview = result.text[:200].replace("\n", " ")
        _LOGGER.info(
            "#%d | document='%s' | chunk_id=%d | score=%.4f | distance=%.4f | "
            "text='%s%s'",
            rank,
            result.document_name,
            result.chunk_id,
            result.score,
            result.distance,
            preview,
            "..." if len(result.text) > 200 else "",
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
