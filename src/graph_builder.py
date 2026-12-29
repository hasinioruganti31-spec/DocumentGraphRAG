
"""graph_builder.py

Builds a keyword co-occurrence knowledge graph for the Document
GraphRAG pipeline.

This module's sole responsibility is reading keyword JSON files (as
produced by ``keyword_extractor.py``) from ``data/keywords/``,
constructing a NetworkX graph in which nodes are keywords and edges
connect keywords that co-occur within the same chunk (weighted by
co-occurrence count), and persisting the graph as GraphML plus JSON
node/edge metadata under ``data/graph/``. It performs no retrieval,
embedding, or LLM-related processing — those responsibilities belong
to other pipeline stages.
"""

import json
import logging
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import networkx as nx


def _configure_logging() -> logging.Logger:
    """Configures and returns the module-level logger.

    Sets up a stream handler writing to stdout with a timestamped,
    leveled log format. Safe to call multiple times; handlers are only
    added once per logger instance.

    Returns:
        A configured ``logging.Logger`` named after this module.
    """
    logger = logging.getLogger("document_graphrag.graph_builder")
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


class KeywordFileNotFoundError(Exception):
    """Raised when the keywords directory or its JSON files are missing.

    This indicates that ``data/keywords/`` does not exist, or that it
    contains no ``.json`` keyword files to build a graph from.
    """


class KeywordFileFormatError(Exception):
    """Raised when a keyword JSON file is malformed or has an unexpected shape.

    This indicates that the file could not be parsed as JSON, or does
    not contain the expected ``chunks``/``keywords`` structure produced
    by ``keyword_extractor.py``.
    """


class GraphBuildError(Exception):
    """Raised when the keyword co-occurrence graph cannot be constructed.

    This wraps any error encountered while adding nodes or edges to the
    underlying NetworkX graph.
    """


class GraphSaveError(Exception):
    """Raised when the graph or its metadata cannot be persisted to disk.

    This indicates a failure to create the graph-output directory, to
    write the GraphML file, or to write the JSON metadata file.
    """


@dataclass(frozen=True)
class KeywordOccurrence:
    """A single keyword occurrence within one document chunk.

    Attributes:
        document_name: The name of the source document.
        chunk_id: The identifier of the chunk the keyword occurred in.
        keyword: The extracted keyword or keyphrase text.
        score: The relevance score assigned to the keyword by
            ``keyword_extractor.py``.
    """

    document_name: str
    chunk_id: int
    keyword: str
    score: float


class GraphBuilder:
    """Builds a keyword co-occurrence graph using NetworkX.

    ``GraphBuilder`` reads keyword JSON files (as produced by
    ``keyword_extractor.py``) from a keywords directory, adds one node
    per distinct keyword, and adds a weighted edge between every pair
    of keywords that co-occur within the same chunk (weight equal to
    the number of chunks in which that pair co-occurs). The resulting
    graph is saved as GraphML alongside a JSON file describing node and
    edge metadata. It performs no retrieval or LLM-related processing.

    Attributes:
        keywords_dir: Directory containing keyword JSON files.
        graph_dir: Directory where the GraphML graph and metadata are
            saved.
        graphml_filename: Filename used for the saved GraphML file.
        metadata_filename: Filename used for the saved metadata JSON
            file.
    """

    KEYWORD_FILE_GLOB: str = "*.json"
    METADATA_ENCODING: str = "utf-8"
    DEFAULT_GRAPHML_FILENAME: str = "keyword_graph.graphml"
    DEFAULT_METADATA_FILENAME: str = "graph_metadata.json"

    def __init__(
        self,
        keywords_dir: Path = Path("data/keywords"),
        graph_dir: Path = Path("data/graph"),
        graphml_filename: str = DEFAULT_GRAPHML_FILENAME,
        metadata_filename: str = DEFAULT_METADATA_FILENAME,
    ) -> None:
        """Initializes the GraphBuilder.

        Args:
            keywords_dir: Directory containing keyword JSON files
                produced by ``keyword_extractor.py``. Defaults to
                ``data/keywords``.
            graph_dir: Directory in which the GraphML graph and
                metadata JSON are saved. Defaults to ``data/graph``.
            graphml_filename: Filename to use for the saved GraphML
                file.
            metadata_filename: Filename to use for the saved metadata
                JSON file.
        """
        self.keywords_dir: Path = keywords_dir
        self.graph_dir: Path = graph_dir
        self.graphml_filename: str = graphml_filename
        self.metadata_filename: str = metadata_filename

    def list_keyword_files(self) -> list[Path]:
        """Locates all keyword JSON files within ``keywords_dir``.

        Returns:
            A sorted list of ``Path`` objects, one per discovered
            keyword JSON file.

        Raises:
            KeywordFileNotFoundError: If ``keywords_dir`` does not
                exist, is not a directory, or contains no ``.json``
                files.
        """
        if not self.keywords_dir.exists():
            raise KeywordFileNotFoundError(
                f"Keywords directory '{self.keywords_dir}' does not exist."
            )
        if not self.keywords_dir.is_dir():
            raise KeywordFileNotFoundError(
                f"Keywords path '{self.keywords_dir}' is not a directory."
            )

        try:
            keyword_files = sorted(self.keywords_dir.glob(self.KEYWORD_FILE_GLOB))
        except OSError as exc:
            raise KeywordFileNotFoundError(
                f"Failed to list keyword files in '{self.keywords_dir}': {exc}"
            ) from exc

        if not keyword_files:
            raise KeywordFileNotFoundError(
                f"No keyword JSON files found in '{self.keywords_dir}'."
            )

        _LOGGER.info(
            "Discovered %d keyword file(s) in '%s'.",
            len(keyword_files),
            self.keywords_dir,
        )
        return keyword_files

    def load_keyword_file(self, keyword_file_path: Path) -> list[KeywordOccurrence]:
        """Loads and validates a single keyword JSON file.

        Args:
            keyword_file_path: Path to the keyword JSON file to load.

        Returns:
            A list of ``KeywordOccurrence`` instances, one per keyword
            occurrence found across every chunk in the file.

        Raises:
            KeywordFileNotFoundError: If ``keyword_file_path`` does not
                exist or is not a regular file.
            KeywordFileFormatError: If the file cannot be parsed as
                JSON, or does not contain the expected
                ``document_name`` and ``chunks`` fields.
        """
        if not keyword_file_path.exists():
            raise KeywordFileNotFoundError(
                f"Keyword file '{keyword_file_path}' does not exist."
            )
        if not keyword_file_path.is_file():
            raise KeywordFileNotFoundError(
                f"Keyword path '{keyword_file_path}' is not a regular file."
            )

        try:
            raw_content = keyword_file_path.read_text(encoding=self.METADATA_ENCODING)
        except OSError as exc:
            raise KeywordFileFormatError(
                f"Failed to read keyword file '{keyword_file_path}': {exc}"
            ) from exc

        try:
            payload = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            raise KeywordFileFormatError(
                f"Failed to parse keyword file '{keyword_file_path}' as "
                f"JSON: {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise KeywordFileFormatError(
                f"Keyword file '{keyword_file_path}' does not contain a "
                f"JSON object."
            )

        document_name = payload.get("document_name")
        chunk_entries = payload.get("chunks")

        if not isinstance(document_name, str) or not document_name:
            raise KeywordFileFormatError(
                f"Keyword file '{keyword_file_path}' is missing a valid "
                f"'document_name' field."
            )
        if not isinstance(chunk_entries, list) or not chunk_entries:
            raise KeywordFileFormatError(
                f"Keyword file '{keyword_file_path}' is missing a valid, "
                f"non-empty 'chunks' list."
            )

        occurrences: list[KeywordOccurrence] = []
        for chunk_entry in chunk_entries:
            chunk_id = chunk_entry.get("chunk_id")
            keyword_entries = chunk_entry.get("keywords")

            if not isinstance(chunk_id, int):
                raise KeywordFileFormatError(
                    f"Chunk entry in '{keyword_file_path}' is missing a "
                    f"valid integer 'chunk_id': {chunk_entry!r}"
                )
            if not isinstance(keyword_entries, list):
                raise KeywordFileFormatError(
                    f"Chunk {chunk_id} in '{keyword_file_path}' is missing a "
                    f"valid 'keywords' list."
                )

            for keyword_entry in keyword_entries:
                keyword_text = keyword_entry.get("text")
                keyword_score = keyword_entry.get("score")

                if not isinstance(keyword_text, str) or not keyword_text:
                    raise KeywordFileFormatError(
                        f"Keyword entry in chunk {chunk_id} of "
                        f"'{keyword_file_path}' is missing valid 'text': "
                        f"{keyword_entry!r}"
                    )
                if not isinstance(keyword_score, (int, float)):
                    raise KeywordFileFormatError(
                        f"Keyword entry '{keyword_text}' in chunk {chunk_id} "
                        f"of '{keyword_file_path}' is missing a valid "
                        f"'score' field."
                    )

                occurrences.append(
                    KeywordOccurrence(
                        document_name=document_name,
                        chunk_id=chunk_id,
                        keyword=keyword_text,
                        score=float(keyword_score),
                    )
                )

        return occurrences

    def load_all_occurrences(
        self, keyword_files: list[Path]
    ) -> list[KeywordOccurrence]:
        """Loads keyword occurrences from every discovered keyword file.

        Args:
            keyword_files: The list of keyword JSON file paths to load,
                typically obtained from ``list_keyword_files``.

        Returns:
            A combined list of ``KeywordOccurrence`` instances across
            every input file.

        Raises:
            KeywordFileNotFoundError: If any file does not exist.
            KeywordFileFormatError: If any file is malformed.
        """
        all_occurrences: list[KeywordOccurrence] = []
        for keyword_file_path in keyword_files:
            all_occurrences.extend(self.load_keyword_file(keyword_file_path))

        _LOGGER.info(
            "Loaded %d keyword occurrence(s) from %d file(s).",
            len(all_occurrences),
            len(keyword_files),
        )
        return all_occurrences

    def build_graph(self, occurrences: list[KeywordOccurrence]) -> nx.Graph:
        """Builds a keyword co-occurrence graph from keyword occurrences.

        Every distinct keyword becomes a node. For every chunk, every
        unordered pair of distinct keywords occurring in that chunk
        contributes (or increments) a weighted edge between them, where
        the weight is the total number of chunks in which that pair
        co-occurs. Each node tracks its total occurrence count and the
        maximum relevance score observed across all its occurrences.

        Args:
            occurrences: The keyword occurrences to build the graph
                from, typically obtained from ``load_all_occurrences``.

        Returns:
            A populated, undirected ``networkx.Graph`` instance.

        Raises:
            GraphBuildError: If ``occurrences`` is empty, or if graph
                construction fails unexpectedly.
        """
        if not occurrences:
            raise GraphBuildError(
                "Cannot build a graph from an empty set of keyword occurrences."
            )

        try:
            graph: nx.Graph = nx.Graph()

            chunk_keywords: dict[tuple[str, int], set[str]] = {}
            for occurrence in occurrences:
                chunk_key = (occurrence.document_name, occurrence.chunk_id)
                chunk_keywords.setdefault(chunk_key, set()).add(occurrence.keyword)

                if graph.has_node(occurrence.keyword):
                    node_data = graph.nodes[occurrence.keyword]
                    node_data["occurrence_count"] += 1
                    node_data["max_score"] = max(
                        node_data["max_score"], occurrence.score
                    )
                else:
                    graph.add_node(
                        occurrence.keyword,
                        occurrence_count=1,
                        max_score=occurrence.score,
                    )

            for keyword_set in chunk_keywords.values():
                for keyword_a, keyword_b in combinations(sorted(keyword_set), 2):
                    if graph.has_edge(keyword_a, keyword_b):
                        graph[keyword_a][keyword_b]["weight"] += 1
                    else:
                        graph.add_edge(keyword_a, keyword_b, weight=1)
        except Exception as exc:
            raise GraphBuildError(f"Failed to build keyword graph: {exc}") from exc

        _LOGGER.info(
            "Built keyword co-occurrence graph: %d node(s), %d edge(s).",
            graph.number_of_nodes(),
            graph.number_of_edges(),
        )
        return graph

    def save_graph(self, graph: nx.Graph) -> tuple[Path, Path]:
        """Saves a keyword graph as GraphML and its metadata as JSON.

        Creates ``graph_dir`` if it does not already exist, then writes
        ``graph`` to ``graphml_filename`` and a JSON metadata file
        describing every node and edge to ``metadata_filename``, both
        inside that directory.

        Args:
            graph: The populated keyword co-occurrence graph to save.

        Returns:
            A tuple ``(graphml_path, metadata_path)`` of the written
            output files.

        Raises:
            GraphSaveError: If the graph directory cannot be created,
                the GraphML file cannot be written, the metadata cannot
                be serialized, or the metadata file cannot be written.
        """
        try:
            self.graph_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise GraphSaveError(
                f"Failed to create graph directory '{self.graph_dir}': {exc}"
            ) from exc

        graphml_path = self.graph_dir / self.graphml_filename
        metadata_path = self.graph_dir / self.metadata_filename

        try:
            nx.write_graphml(graph, graphml_path)
        except Exception as exc:
            raise GraphSaveError(
                f"Failed to write GraphML file '{graphml_path}': {exc}"
            ) from exc

        metadata_payload = {
            "graphml_filename": self.graphml_filename,
            "node_count": graph.number_of_nodes(),
            "edge_count": graph.number_of_edges(),
            "nodes": [
                {
                    "keyword": node_name,
                    "occurrence_count": node_data["occurrence_count"],
                    "max_score": node_data["max_score"],
                }
                for node_name, node_data in graph.nodes(data=True)
            ],
            "edges": [
                {
                    "source": source_node,
                    "target": target_node,
                    "weight": edge_data["weight"],
                }
                for source_node, target_node, edge_data in graph.edges(data=True)
            ],
        }

        try:
            serialized_metadata = json.dumps(
                metadata_payload, ensure_ascii=False, indent=2
            )
        except (TypeError, ValueError) as exc:
            raise GraphSaveError(
                f"Failed to serialize graph metadata: {exc}"
            ) from exc

        try:
            metadata_path.write_text(
                serialized_metadata, encoding=self.METADATA_ENCODING
            )
        except OSError as exc:
            raise GraphSaveError(
                f"Failed to write metadata file '{metadata_path}': {exc}"
            ) from exc

        _LOGGER.info(
            "Saved keyword graph (%d nodes, %d edges) to '%s' with metadata "
            "'%s'.",
            graph.number_of_nodes(),
            graph.number_of_edges(),
            graphml_path,
            metadata_path,
        )
        return graphml_path, metadata_path

    def build_and_save(self) -> tuple[Path, Path]:
        """Runs the full graph-building pipeline end to end.

        Discovers keyword files, loads all keyword occurrences, builds
        the keyword co-occurrence graph, and saves it plus its metadata
        to ``graph_dir``.

        Returns:
            A tuple ``(graphml_path, metadata_path)`` of the written
            output files.

        Raises:
            KeywordFileNotFoundError: If no keyword files are found.
            KeywordFileFormatError: If any keyword file is malformed.
            GraphBuildError: If graph construction fails.
            GraphSaveError: If the results cannot be saved.
        """
        keyword_files = self.list_keyword_files()
        occurrences = self.load_all_occurrences(keyword_files)
        graph = self.build_graph(occurrences)
        return self.save_graph(graph)


def main() -> int:
    """Entry point for manually testing keyword graph construction.

    Builds a keyword co-occurrence graph from every keyword JSON file
    found in the default ``data/keywords`` directory and saves it to
    the default ``data/graph`` directory.

    Returns:
        Process exit code: ``0`` on success, ``1`` on failure.
    """
    try:
        builder = GraphBuilder()
        graphml_path, metadata_path = builder.build_and_save()
    except (
        KeywordFileNotFoundError,
        KeywordFileFormatError,
        GraphBuildError,
        GraphSaveError,
    ) as exc:
        _LOGGER.error("Graph build failed: %s", exc)
        return 1

    _LOGGER.info(
        "Graph build succeeded: graphml='%s', metadata='%s'.",
        graphml_path,
        metadata_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
