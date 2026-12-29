
"""hybrid_retriever.py

Performs hybrid (vector + graph) retrieval of document chunks for the
Document GraphRAG pipeline.

This module's sole responsibility is combining dense vector search
(via a FAISS index over chunk embeddings) with keyword-graph traversal
(via a NetworkX GraphML graph of keyword co-occurrences) to retrieve
the most relevant chunks for a user query. It performs no LLM calls
and no answer generation — those responsibilities belong to a later
pipeline stage.
"""

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import faiss
import networkx as nx
import numpy as np
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer


def _configure_logging() -> logging.Logger:
    """Configures and returns the module-level logger.

    Sets up a stream handler writing to stdout with a timestamped,
    leveled log format. Safe to call multiple times; handlers are only
    added once per logger instance.

    Returns:
        A configured ``logging.Logger`` named after this module.
    """
    logger = logging.getLogger("document_graphrag.hybrid_retriever")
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


class GraphFileNotFoundError(Exception):
    """Raised when the GraphML graph file is missing.

    This indicates that the configured ``keyword_graph.graphml`` file
    does not exist on disk.
    """


class GraphLoadError(Exception):
    """Raised when the GraphML graph file cannot be loaded.

    This wraps any error encountered while parsing the GraphML file
    into a NetworkX graph.
    """


class QueryProcessingError(Exception):
    """Raised when the user query cannot be embedded or have keywords extracted.

    This indicates an empty/whitespace-only query, or a failure in the
    underlying SentenceTransformer or KeyBERT models.
    """


class RetrievalSearchError(Exception):
    """Raised when vector search, graph traversal, or result merging fails.

    This wraps any error encountered while querying the FAISS index,
    traversing the keyword graph, or combining their results.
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
class RankedChunk:
    """A single retrieved chunk with its combined relevance score.

    Attributes:
        document_name: The name of the source document.
        chunk_id: The identifier of the chunk within its source
            document, as assigned by ``text_chunker.py``.
        text: The chunk's text content.
        vector_score: The similarity score derived from FAISS vector
            search, in ``[0.0, 1.0]``. Zero if the chunk was found only
            via graph traversal.
        graph_score: The relevance score derived from keyword-graph
            traversal, in ``[0.0, 1.0]``. Zero if the chunk was found
            only via vector search.
        combined_score: The weighted combination of ``vector_score``
            and ``graph_score`` used for final ranking.
    """

    document_name: str
    chunk_id: int
    text: str
    vector_score: float
    graph_score: float
    combined_score: float


class HybridRetriever:
    """Retrieves chunks using a combination of vector and graph search.

    ``HybridRetriever`` loads a pre-built FAISS index and a keyword
    co-occurrence graph. For a given query, it performs dense vector
    search over chunk embeddings, extracts query keywords with
    KeyBERT, traverses the keyword graph outward from those keywords
    to find related keywords, matches those related keywords back to
    chunks that contain them, and merges both result sets into a
    single ranked list. It performs no LLM calls.

    Attributes:
        faiss_dir: Directory containing the FAISS index and its
            metadata JSON.
        embeddings_dir: Directory containing per-document embedding
            metadata JSON files.
        chunks_dir: Directory containing per-document chunk JSON files.
        keywords_dir: Directory containing per-document keyword JSON
            files, used to match graph keywords back to chunks.
        graph_path: Path to the GraphML keyword co-occurrence graph.
        model_name: Identifier of the SentenceTransformer model used to
            embed queries.
        vector_weight: Weight applied to vector-search scores when
            computing the combined score.
        graph_weight: Weight applied to graph-search scores when
            computing the combined score.
        traversal_depth: Number of hops to traverse in the keyword
            graph from each extracted query keyword.
    """

    METADATA_ENCODING: str = "utf-8"
    DEFAULT_INDEX_FILENAME: str = "index.faiss"
    DEFAULT_METADATA_FILENAME: str = "metadata.json"
    DEFAULT_MODEL_NAME: str = "all-MiniLM-L6-v2"
    DEFAULT_TOP_K: int = 5
    DEFAULT_VECTOR_WEIGHT: float = 0.6
    DEFAULT_GRAPH_WEIGHT: float = 0.4
    DEFAULT_TRAVERSAL_DEPTH: int = 1
    DEFAULT_QUERY_KEYWORD_COUNT: int = 5

    def __init__(
        self,
        faiss_dir: Path = Path("data/faiss"),
        embeddings_dir: Path = Path("data/embeddings"),
        chunks_dir: Path = Path("data/chunks"),
        keywords_dir: Path = Path("data/keywords"),
        graph_path: Path = Path("data/graph/keyword_graph.graphml"),
        model_name: str = DEFAULT_MODEL_NAME,
        index_filename: str = DEFAULT_INDEX_FILENAME,
        metadata_filename: str = DEFAULT_METADATA_FILENAME,
        vector_weight: float = DEFAULT_VECTOR_WEIGHT,
        graph_weight: float = DEFAULT_GRAPH_WEIGHT,
        traversal_depth: int = DEFAULT_TRAVERSAL_DEPTH,
    ) -> None:
        """Initializes the HybridRetriever and loads all required resources.

        Args:
            faiss_dir: Directory containing the FAISS index and its
                metadata JSON. Defaults to ``data/faiss``.
            embeddings_dir: Directory containing per-document embedding
                metadata JSON files. Defaults to ``data/embeddings``.
            chunks_dir: Directory containing per-document chunk JSON
                files. Defaults to ``data/chunks``.
            keywords_dir: Directory containing per-document keyword
                JSON files. Defaults to ``data/keywords``.
            graph_path: Path to the GraphML keyword co-occurrence
                graph. Defaults to
                ``data/graph/keyword_graph.graphml``.
            model_name: Identifier of the SentenceTransformer model
                used to embed queries.
            index_filename: Filename of the saved FAISS index within
                ``faiss_dir``.
            metadata_filename: Filename of the saved FAISS metadata
                JSON within ``faiss_dir``.
            vector_weight: Weight applied to vector-search scores.
                Must be non-negative.
            graph_weight: Weight applied to graph-search scores. Must
                be non-negative.
            traversal_depth: Number of hops to traverse in the keyword
                graph from each extracted query keyword. Must be
                non-negative.

        Raises:
            FAISSIndexNotFoundError: If the FAISS index or metadata
                file does not exist.
            FAISSMetadataFormatError: If the FAISS metadata file is
                malformed.
            GraphFileNotFoundError: If the graph file does not exist.
            GraphLoadError: If the graph file cannot be parsed.
            QueryProcessingError: If the SentenceTransformer or KeyBERT
                models cannot be loaded, or if the weight/depth
                parameters are invalid.
        """
        if vector_weight < 0:
            raise QueryProcessingError(
                f"vector_weight must be non-negative, got {vector_weight}."
            )
        if graph_weight < 0:
            raise QueryProcessingError(
                f"graph_weight must be non-negative, got {graph_weight}."
            )
        if traversal_depth < 0:
            raise QueryProcessingError(
                f"traversal_depth must be non-negative, got {traversal_depth}."
            )

        self.faiss_dir: Path = faiss_dir
        self.embeddings_dir: Path = embeddings_dir
        self.chunks_dir: Path = chunks_dir
        self.keywords_dir: Path = keywords_dir
        self.graph_path: Path = graph_path
        self.model_name: str = model_name
        self.index_filename: str = index_filename
        self.metadata_filename: str = metadata_filename
        self.vector_weight: float = vector_weight
        self.graph_weight: float = graph_weight
        self.traversal_depth: int = traversal_depth

        self._index = self._load_index()
        self._vector_ranges = self._load_index_metadata()
        self._graph = self._load_graph()

        try:
            self._embedding_model = SentenceTransformer(model_name)
        except Exception as exc:
            raise QueryProcessingError(
                f"Failed to load SentenceTransformer model '{model_name}': {exc}"
            ) from exc

        try:
            self._keyword_model = KeyBERT(model=model_name)
        except Exception as exc:
            raise QueryProcessingError(
                f"Failed to load KeyBERT model '{model_name}': {exc}"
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

    def _load_graph(self) -> nx.Graph:
        """Loads the keyword co-occurrence graph from GraphML.

        Returns:
            The loaded ``networkx.Graph`` instance.

        Raises:
            GraphFileNotFoundError: If ``graph_path`` does not exist or
                is not a regular file.
            GraphLoadError: If the file cannot be parsed as a valid
                GraphML graph.
        """
        if not self.graph_path.exists():
            raise GraphFileNotFoundError(
                f"Graph file '{self.graph_path}' does not exist."
            )
        if not self.graph_path.is_file():
            raise GraphFileNotFoundError(
                f"Graph path '{self.graph_path}' is not a regular file."
            )

        try:
            graph = nx.read_graphml(self.graph_path)
        except Exception as exc:
            raise GraphLoadError(
                f"Failed to load GraphML file '{self.graph_path}': {exc}"
            ) from exc

        _LOGGER.info(
            "Loaded keyword graph from '%s': %d node(s), %d edge(s).",
            self.graph_path,
            graph.number_of_nodes(),
            graph.number_of_edges(),
        )
        return graph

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

    def _load_chunk_records(self, document_name: str) -> list[dict]:
        """Loads the raw chunk records for a single document.

        Args:
            document_name: The document whose chunk file should be
                loaded.

        Returns:
            The list of raw chunk dictionaries as written by
            ``text_chunker.py``.

        Raises:
            ChunkFileNotFoundError: If the chunk file does not exist.
            ChunkFileFormatError: If the chunk file is malformed.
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

        return chunk_entries

    def _load_chunk_text(self, document_name: str, chunk_id: int) -> str:
        """Loads the text of a single chunk from its document's chunk file.

        Args:
            document_name: The document containing the target chunk.
            chunk_id: The identifier of the target chunk.

        Returns:
            The text content of the requested chunk.

        Raises:
            ChunkFileNotFoundError: If the chunk file does not exist.
            ChunkFileFormatError: If the chunk file is malformed, or
                does not contain the requested ``chunk_id``.
        """
        chunk_entries = self._load_chunk_records(document_name)

        for entry in chunk_entries:
            if entry.get("chunk_id") == chunk_id:
                text = entry.get("text")
                if not isinstance(text, str):
                    raise ChunkFileFormatError(
                        f"Chunk {chunk_id} of document '{document_name}' is "
                        f"missing valid 'text' content."
                    )
                return text

        raise ChunkFileFormatError(
            f"Chunk id {chunk_id} not found for document '{document_name}'."
        )

    def _extract_query_keywords(
        self, query: str, keyword_count: int
    ) -> list[str]:
        """Extracts keywords from a query using KeyBERT.

        Args:
            query: The user's natural-language query.
            keyword_count: The maximum number of keywords to extract.

        Returns:
            A list of extracted keyword/keyphrase strings.

        Raises:
            QueryProcessingError: If keyword extraction fails.
        """
        try:
            raw_keywords = self._keyword_model.extract_keywords(
                query,
                keyphrase_ngram_range=(1, 2),
                stop_words="english",
                top_n=keyword_count,
            )
        except Exception as exc:
            raise QueryProcessingError(
                f"KeyBERT query keyword extraction failed: {exc}"
            ) from exc

        return [keyword_text for keyword_text, _ in raw_keywords]

    def _vector_search(
        self, query: str, top_k: int
    ) -> dict[tuple[str, int], float]:
        """Performs FAISS vector search for a query.

        Args:
            query: The user's natural-language query.
            top_k: The number of nearest chunks to retrieve.

        Returns:
            A dictionary mapping ``(document_name, chunk_id)`` to a
            vector similarity score in ``[0.0, 1.0]``.

        Raises:
            QueryProcessingError: If the query cannot be embedded.
            RetrievalSearchError: If the FAISS search fails, or a
                result row cannot be resolved.
            EmbeddingMetadataNotFoundError: If a resolved document's
                embedding metadata file is missing.
            EmbeddingMetadataFormatError: If a resolved document's
                embedding metadata is malformed.
        """
        if not query or not query.strip():
            raise QueryProcessingError("Cannot embed an empty or whitespace-only query.")

        try:
            query_vector = self._embedding_model.encode(
                [query], convert_to_numpy=True, show_progress_bar=False
            )
        except Exception as exc:
            raise QueryProcessingError(f"Failed to embed query: {exc}") from exc

        query_vector = np.asarray(query_vector, dtype=np.float32)

        try:
            distances, row_indices = self._index.search(query_vector, top_k)
        except Exception as exc:
            raise RetrievalSearchError(f"FAISS search failed: {exc}") from exc

        embedding_metadata_cache: dict[str, dict[int, int]] = {}
        vector_scores: dict[tuple[str, int], float] = {}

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

            score = 1.0 / (1.0 + float(distance))
            key = (document_name, chunk_id)
            vector_scores[key] = max(vector_scores.get(key, 0.0), score)

        _LOGGER.info("Vector search returned %d chunk(s).", len(vector_scores))
        return vector_scores

    def _graph_search(
        self, query_keywords: list[str]
    ) -> dict[tuple[str, int], float]:
        """Performs keyword-graph traversal and maps results to chunks.

        For every extracted query keyword present in the graph,
        traverses outward up to ``traversal_depth`` hops to find
        related keywords, then scans every keyword JSON file to find
        chunks containing any of those related keywords, scoring each
        chunk by the maximum relevance score among its matched
        keywords.

        Args:
            query_keywords: The keywords extracted from the user query.

        Returns:
            A dictionary mapping ``(document_name, chunk_id)`` to a
            graph relevance score in ``[0.0, 1.0]``.

        Raises:
            RetrievalSearchError: If graph traversal fails
                unexpectedly.
        """
        related_keywords: set[str] = set()

        for query_keyword in query_keywords:
            if query_keyword not in self._graph:
                continue
            related_keywords.add(query_keyword)

            try:
                for neighbor in nx.single_source_shortest_path_length(
                    self._graph, query_keyword, cutoff=self.traversal_depth
                ):
                    related_keywords.add(neighbor)
            except Exception as exc:
                raise RetrievalSearchError(
                    f"Graph traversal from keyword '{query_keyword}' failed: {exc}"
                ) from exc

        if not related_keywords:
            _LOGGER.info("No query keywords matched the keyword graph.")
            return {}

        graph_scores: dict[tuple[str, int], float] = {}

        if not self.keywords_dir.exists() or not self.keywords_dir.is_dir():
            _LOGGER.warning(
                "Keywords directory '%s' is unavailable; skipping graph "
                "score resolution.",
                self.keywords_dir,
            )
            return {}

        for keyword_file_path in sorted(self.keywords_dir.glob("*.json")):
            try:
                raw_content = keyword_file_path.read_text(
                    encoding=self.METADATA_ENCODING
                )
                payload = json.loads(raw_content)
            except (OSError, json.JSONDecodeError) as exc:
                _LOGGER.warning(
                    "Skipping unreadable keyword file '%s': %s",
                    keyword_file_path,
                    exc,
                )
                continue

            document_name = payload.get("document_name")
            chunk_entries = payload.get("chunks")
            if not isinstance(document_name, str) or not isinstance(
                chunk_entries, list
            ):
                continue

            for chunk_entry in chunk_entries:
                chunk_id = chunk_entry.get("chunk_id")
                keyword_entries = chunk_entry.get("keywords")
                if not isinstance(chunk_id, int) or not isinstance(
                    keyword_entries, list
                ):
                    continue

                best_score = 0.0
                for keyword_entry in keyword_entries:
                    keyword_text = keyword_entry.get("text")
                    keyword_score = keyword_entry.get("score")
                    if (
                        keyword_text in related_keywords
                        and isinstance(keyword_score, (int, float))
                    ):
                        best_score = max(best_score, float(keyword_score))

                if best_score > 0.0:
                    key = (document_name, chunk_id)
                    graph_scores[key] = max(graph_scores.get(key, 0.0), best_score)

        _LOGGER.info(
            "Graph search matched %d related keyword(s), %d chunk(s).",
            len(related_keywords),
            len(graph_scores),
        )
        return graph_scores

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        query_keyword_count: int = DEFAULT_QUERY_KEYWORD_COUNT,
    ) -> list[RankedChunk]:
        """Retrieves the top-k most relevant chunks using hybrid search.

        Combines FAISS vector search results with keyword-graph
        traversal results, computing a weighted combined score for
        every chunk found by either method, and returns the top-k
        chunks by combined score.

        Args:
            query: The user's natural-language query.
            top_k: The number of top results to return. Must be
                positive.
            query_keyword_count: The maximum number of keywords to
                extract from the query for graph traversal. Must be
                positive.

        Returns:
            A list of ``RankedChunk`` instances, ordered by descending
            combined score.

        Raises:
            QueryProcessingError: If the query cannot be embedded or
                keywords cannot be extracted, or if parameters are
                invalid.
            RetrievalSearchError: If vector search or graph traversal
                fails.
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
            raise QueryProcessingError(f"top_k must be positive, got {top_k}.")
        if query_keyword_count <= 0:
            raise QueryProcessingError(
                f"query_keyword_count must be positive, got {query_keyword_count}."
            )

        vector_scores = self._vector_search(query, top_k=top_k)
        query_keywords = self._extract_query_keywords(query, query_keyword_count)
        graph_scores = self._graph_search(query_keywords)

        all_keys = set(vector_scores.keys()) | set(graph_scores.keys())
        ranked_chunks: list[RankedChunk] = []

        for document_name, chunk_id in all_keys:
            vector_score = vector_scores.get((document_name, chunk_id), 0.0)
            graph_score = graph_scores.get((document_name, chunk_id), 0.0)
            combined_score = (
                self.vector_weight * vector_score + self.graph_weight * graph_score
            )
            chunk_text = self._load_chunk_text(document_name, chunk_id)

            ranked_chunks.append(
                RankedChunk(
                    document_name=document_name,
                    chunk_id=chunk_id,
                    text=chunk_text,
                    vector_score=vector_score,
                    graph_score=graph_score,
                    combined_score=combined_score,
                )
            )

        ranked_chunks.sort(key=lambda entry: entry.combined_score, reverse=True)
        top_results = ranked_chunks[:top_k]

        _LOGGER.info(
            "Hybrid retrieval returned %d chunk(s) for query of length %d "
            "(top_k=%d).",
            len(top_results),
            len(query),
            top_k,
        )
        return top_results


def main() -> int:
    """Entry point for manually testing hybrid retrieval.

    Expects a single command-line argument: the query text to search
    for. Loads the default FAISS index, keyword graph, and supporting
    metadata, and logs the top-k retrieved chunks with their scores.

    Returns:
        Process exit code: ``0`` on success, ``1`` on failure or
        invalid usage.
    """
    if len(sys.argv) != 2:
        _LOGGER.error("Usage: python hybrid_retriever.py \"<query text>\"")
        return 1

    query = sys.argv[1]

    try:
        retriever = HybridRetriever()
        results = retriever.retrieve(query, top_k=HybridRetriever.DEFAULT_TOP_K)
    except (
        FAISSIndexNotFoundError,
        FAISSMetadataFormatError,
        EmbeddingMetadataNotFoundError,
        EmbeddingMetadataFormatError,
        ChunkFileNotFoundError,
        ChunkFileFormatError,
        GraphFileNotFoundError,
        GraphLoadError,
        QueryProcessingError,
        RetrievalSearchError,
    ) as exc:
        _LOGGER.error("Hybrid retrieval failed: %s", exc)
        return 1

    if not results:
        _LOGGER.info("No results found for query: '%s'", query)
        return 0

    for rank, result in enumerate(results, start=1):
        preview = result.text[:200].replace("\n", " ")
        _LOGGER.info(
            "#%d | document='%s' | chunk_id=%d | combined=%.4f | "
            "vector=%.4f | graph=%.4f | text='%s%s'",
            rank,
            result.document_name,
            result.chunk_id,
            result.combined_score,
            result.vector_score,
            result.graph_score,
            preview,
            "..." if len(result.text) > 200 else "",
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
