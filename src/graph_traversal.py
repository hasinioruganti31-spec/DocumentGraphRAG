
"""graph_traversal.py

Traverses the keyword co-occurrence knowledge graph for the Document
GraphRAG pipeline.

This module's sole responsibility is loading the GraphML graph built
by ``graph_builder.py`` and performing breadth-first traversal from a
given keyword out to a configurable depth, returning the set of
visited nodes and edges encountered along the way. It also supports
listing the first N node names in the graph for quick inspection. It
performs no graph construction, retrieval, embedding, or LLM-related
processing — those responsibilities belong to other pipeline stages.
"""

import logging
import sys
from collections import deque
from dataclasses import dataclass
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
    logger = logging.getLogger("document_graphrag.graph_traversal")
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


class KeywordNotFoundError(Exception):
    """Raised when a requested starting keyword is not present in the graph.

    This indicates that the keyword passed to a traversal operation
    does not exist as a node in the loaded graph.
    """


class TraversalError(Exception):
    """Raised when graph traversal itself fails.

    This wraps invalid traversal parameters (such as a non-positive
    depth) or unexpected errors encountered while walking the graph.
    """


@dataclass(frozen=True)
class TraversedEdge:
    """A single edge encountered during graph traversal.

    Attributes:
        source: The keyword at the source end of the edge.
        target: The keyword at the target end of the edge.
        weight: The co-occurrence weight assigned to this edge by
            ``graph_builder.py``.
    """

    source: str
    target: str
    weight: float


@dataclass(frozen=True)
class TraversalResult:
    """The result of a breadth-first traversal from a starting keyword.

    Attributes:
        start_keyword: The keyword traversal began from.
        depth: The maximum traversal depth that was requested.
        visited_nodes: The list of keyword nodes visited, in the order
            they were first discovered (the starting keyword is always
            first).
        visited_edges: The list of edges encountered while traversing
            between visited nodes.
        node_depths: A mapping from each visited node to the BFS depth
            at which it was first discovered (the starting keyword is
            at depth ``0``).
    """

    start_keyword: str
    depth: int
    visited_nodes: list[str]
    visited_edges: list[TraversedEdge]
    node_depths: dict[str, int]


class GraphTraversal:
    """Performs breadth-first traversal over the keyword co-occurrence graph.

    ``GraphTraversal`` loads a GraphML graph (as produced by
    ``graph_builder.py``), and supports finding the direct neighbors of
    a keyword, performing a configurable-depth breadth-first search
    that returns every node and edge visited along the way, and
    listing node names for quick inspection. It performs no graph
    construction.

    Attributes:
        graph_path: Path to the GraphML file to load.
    """

    DEFAULT_LIST_LIMIT: int = 50

    def __init__(
        self,
        graph_path: Path = Path("data/graph/keyword_graph.graphml"),
    ) -> None:
        """Initializes the GraphTraversal and loads the graph from disk.

        Args:
            graph_path: Path to the GraphML file produced by
                ``graph_builder.py``. Defaults to
                ``data/graph/keyword_graph.graphml``.

        Raises:
            GraphFileNotFoundError: If ``graph_path`` does not exist or
                is not a regular file.
            GraphLoadError: If the file cannot be parsed as a valid
                GraphML graph.
        """
        self.graph_path: Path = graph_path
        self._graph: nx.Graph = self._load_graph()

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

    def get_neighbors(self, keyword: str) -> list[str]:
        """Finds the direct neighbors of a keyword in the graph.

        Args:
            keyword: The keyword whose direct neighbors should be
                found.

        Returns:
            A sorted list of neighboring keyword names.

        Raises:
            KeywordNotFoundError: If ``keyword`` is not a node in the
                loaded graph.
        """
        if keyword not in self._graph:
            raise KeywordNotFoundError(
                f"Keyword '{keyword}' was not found in the graph."
            )

        neighbors = sorted(self._graph.neighbors(keyword))

        _LOGGER.info(
            "Found %d neighbor(s) for keyword '%s'.", len(neighbors), keyword
        )
        return neighbors

    def traverse(self, start_keyword: str, depth: int = 1) -> TraversalResult:
        """Performs a breadth-first traversal from a starting keyword.

        Explores the graph outward from ``start_keyword`` up to
        ``depth`` hops, collecting every node visited and every edge
        traversed between visited nodes.

        Args:
            start_keyword: The keyword to begin traversal from.
            depth: The maximum number of hops to traverse. Must be
                non-negative; a depth of ``0`` returns only the
                starting keyword with no edges.

        Returns:
            A ``TraversalResult`` describing the visited nodes, edges,
            and per-node discovery depths.

        Raises:
            KeywordNotFoundError: If ``start_keyword`` is not a node in
                the loaded graph.
            TraversalError: If ``depth`` is negative, or if an
                unexpected error occurs while traversing the graph.
        """
        if start_keyword not in self._graph:
            raise KeywordNotFoundError(
                f"Keyword '{start_keyword}' was not found in the graph."
            )
        if depth < 0:
            raise TraversalError(f"depth must be non-negative, got {depth}.")

        try:
            node_depths: dict[str, int] = {start_keyword: 0}
            visited_nodes: list[str] = [start_keyword]
            visited_edges: list[TraversedEdge] = []
            seen_edge_keys: set[frozenset[str]] = set()

            queue: deque[str] = deque([start_keyword])

            while queue:
                current_node = queue.popleft()
                current_depth = node_depths[current_node]

                if current_depth >= depth:
                    continue

                for neighbor in sorted(self._graph.neighbors(current_node)):
                    edge_key = frozenset((current_node, neighbor))
                    if edge_key not in seen_edge_keys:
                        seen_edge_keys.add(edge_key)
                        edge_data = self._graph.get_edge_data(current_node, neighbor)
                        edge_weight = float(edge_data.get("weight", 1.0))
                        visited_edges.append(
                            TraversedEdge(
                                source=current_node,
                                target=neighbor,
                                weight=edge_weight,
                            )
                        )

                    if neighbor not in node_depths:
                        node_depths[neighbor] = current_depth + 1
                        visited_nodes.append(neighbor)
                        queue.append(neighbor)
        except (KeywordNotFoundError, TraversalError):
            raise
        except Exception as exc:
            raise TraversalError(
                f"Failed to traverse graph from '{start_keyword}': {exc}"
            ) from exc

        _LOGGER.info(
            "Traversal from '%s' (depth=%d) visited %d node(s), %d edge(s).",
            start_keyword,
            depth,
            len(visited_nodes),
            len(visited_edges),
        )
        return TraversalResult(
            start_keyword=start_keyword,
            depth=depth,
            visited_nodes=visited_nodes,
            visited_edges=visited_edges,
            node_depths=node_depths,
        )

    def list_node_names(self, limit: int = DEFAULT_LIST_LIMIT) -> list[str]:
        """Returns the first ``limit`` node names in the graph.

        Node names are sorted alphabetically before truncation, giving
        a stable, deterministic result across runs.

        Args:
            limit: The maximum number of node names to return. Must be
                positive.

        Returns:
            A list of up to ``limit`` keyword node names, sorted
            alphabetically.

        Raises:
            TraversalError: If ``limit`` is not positive.
        """
        if limit <= 0:
            raise TraversalError(f"limit must be positive, got {limit}.")

        node_names = sorted(str(node) for node in self._graph.nodes)
        limited_names = node_names[:limit]

        _LOGGER.info(
            "Listing %d of %d total node(s) in the graph.",
            len(limited_names),
            len(node_names),
        )
        return limited_names

    def print_node_names(self, limit: int = DEFAULT_LIST_LIMIT) -> None:
        """Prints the first ``limit`` node names in the graph to the log.

        Args:
            limit: The maximum number of node names to print. Must be
                positive.

        Raises:
            TraversalError: If ``limit`` is not positive.
        """
        limited_names = self.list_node_names(limit=limit)

        _LOGGER.info(
            "First %d node name(s) in graph '%s':",
            len(limited_names),
            self.graph_path,
        )
        for index, node_name in enumerate(limited_names, start=1):
            _LOGGER.info(" %d. %s", index, node_name)


def _run_list_mode() -> int:
    """Runs the graph in list mode, printing the first 50 node names.

    Loads the default keyword graph and prints its first 50 node names
    to the log, then exits.

    Returns:
        Process exit code: ``0`` on success, ``1`` on failure.
    """
    try:
        traversal = GraphTraversal()
        traversal.print_node_names(limit=GraphTraversal.DEFAULT_LIST_LIMIT)
    except (GraphFileNotFoundError, GraphLoadError, TraversalError) as exc:
        _LOGGER.error("Failed to list graph nodes: %s", exc)
        return 1

    return 0


def main() -> int:
    """Entry point for manually testing graph traversal.

    Supports two usage modes:

    1. ``python graph_traversal.py --list`` — loads the default graph
       and prints the first 50 keyword node names, then exits.
    2. ``python graph_traversal.py <start_keyword> <depth>`` — loads
       the default graph and performs a breadth-first traversal from
       ``start_keyword`` out to ``depth`` hops, logging the visited
       nodes and edges.

    Returns:
        Process exit code: ``0`` on success, ``1`` on failure or
        invalid usage.
    """
    if len(sys.argv) == 2 and sys.argv[1] == "--list":
        return _run_list_mode()

    if len(sys.argv) != 3:
        _LOGGER.error(
            "Usage: python graph_traversal.py <start_keyword> <depth> | "
            "python graph_traversal.py --list"
        )
        return 1

    start_keyword = sys.argv[1]

    try:
        depth = int(sys.argv[2])
    except ValueError:
        _LOGGER.error("Depth must be an integer, got '%s'.", sys.argv[2])
        return 1

    try:
        traversal = GraphTraversal()
        result = traversal.traverse(start_keyword, depth=depth)
    except (
        GraphFileNotFoundError,
        GraphLoadError,
        KeywordNotFoundError,
        TraversalError,
    ) as exc:
        _LOGGER.error("Graph traversal failed: %s", exc)
        return 1

    _LOGGER.info(
        "Traversal succeeded: %d node(s) visited, %d edge(s) visited.",
        len(result.visited_nodes),
        len(result.visited_edges),
    )
    for node in result.visited_nodes:
        _LOGGER.info(" Node: '%s' (depth=%d)", node, result.node_depths[node])
    for edge in result.visited_edges:
        _LOGGER.info(
            " Edge: '%s' -- '%s' (weight=%.2f)",
            edge.source,
            edge.target,
            edge.weight,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
