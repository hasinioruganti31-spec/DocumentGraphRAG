"""config.py

Centralized, reusable configuration for the Document GraphRAG system.

This module defines a single immutable ``Config`` dataclass that holds
every filesystem path and tunable setting required by the pipeline
(document ingestion, chunking, embedding, keyword extraction, vector
storage, graph storage, and LLM-based generation/retrieval). Values are
sourced from environment variables (via a ``.env`` file, loaded with
python-dotenv) with sensible defaults, so every module in the project
can import and share a single, consistent configuration instance.
"""

import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


class ConfigurationError(Exception):
    """Raised when the project configuration cannot be built or validated.

    This wraps issues such as invalid numeric environment variable
    values, or failure to create required data directories.
    """


def _configure_logging() -> logging.Logger:
    """Configures and returns the module-level logger.

    Sets up a stream handler writing to stdout with a timestamped,
    leveled log format. Safe to call multiple times; handlers are only
    added once per logger instance.

    Returns:
        A configured ``logging.Logger`` named after this module.
    """
    logger = logging.getLogger("document_graphrag.config")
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


def _load_environment_variables() -> None:
    """Loads environment variables from a ``.env`` file, if present.

    Searches for a ``.env`` file starting from the current working
    directory upward (python-dotenv's default discovery behavior). If
    no ``.env`` file is found, existing environment variables are used
    as-is and no error is raised.
    """
    try:
        dotenv_path = load_dotenv()
        if dotenv_path:
            _LOGGER.debug("Loaded environment variables from '.env' file.")
        else:
            _LOGGER.debug(
                "No '.env' file found; relying on existing environment variables."
            )
    except OSError as exc:
        _LOGGER.warning("Failed to load '.env' file: %s", exc)


def _get_str_env(name: str, default: str) -> str:
    """Reads a string environment variable, falling back to a default.

    Args:
        name: The environment variable name.
        default: The value to use if the variable is unset or empty.

    Returns:
        The environment variable value, or ``default`` if unset/empty.
    """
    value = os.environ.get(name, "").strip()
    return value if value else default


def _get_int_env(name: str, default: int) -> int:
    """Reads an integer environment variable, falling back to a default.

    Args:
        name: The environment variable name.
        default: The value to use if the variable is unset or invalid.

    Returns:
        The parsed integer value, or ``default`` if unset or invalid.

    Raises:
        ConfigurationError: If the variable is set but cannot be parsed
            as an integer.
    """
    raw_value = os.environ.get(name)
    if raw_value is None or raw_value.strip() == "":
        return default
    try:
        return int(raw_value.strip())
    except ValueError as exc:
        raise ConfigurationError(
            f"Environment variable '{name}' must be an integer, got '{raw_value}'."
        ) from exc


@dataclass(frozen=True)
class ProjectPaths:
    """Filesystem paths used throughout the Document GraphRAG pipeline.

    All paths are resolved absolute ``Path`` objects, rooted at
    ``project_root``. This dataclass is frozen to prevent accidental
    mutation of shared path configuration at runtime.

    Attributes:
        project_root: The root directory of the project.
        data_dir: The top-level ``data`` directory.
        documents_dir: Directory holding raw source documents.
        processed_dir: Directory holding cleaned/normalized document text.
        chunks_dir: Directory holding chunked document segments.
        embeddings_dir: Directory holding vector embeddings.
        keywords_dir: Directory holding extracted keywords/entities.
    """

    project_root: Path
    data_dir: Path
    documents_dir: Path
    processed_dir: Path
    chunks_dir: Path
    embeddings_dir: Path
    keywords_dir: Path

    def all_directories(self) -> tuple[Path, ...]:
        """Returns every directory defined in this configuration.

        Returns:
            A tuple of all ``Path`` attributes, in a stable, deterministic
            order, suitable for bulk creation or validation.
        """
        return (
            self.data_dir,
            self.documents_dir,
            self.processed_dir,
            self.chunks_dir,
            self.embeddings_dir,
            self.keywords_dir,
        )

    def ensure_exist(self) -> None:
        """Creates every directory in this configuration if missing.

        Raises:
            ConfigurationError: If any directory cannot be created due
                to an OS-level error (e.g. permissions, or a name
                collision with a non-directory file).
        """
        for directory_path in self.all_directories():
            try:
                if directory_path.exists() and not directory_path.is_dir():
                    raise ConfigurationError(
                        f"Path '{directory_path}' exists and is not a directory."
                    )
                directory_path.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise ConfigurationError(
                    f"Failed to create directory '{directory_path}': {exc}"
                ) from exc


@dataclass(frozen=True)
class PipelineSettings:
    """Tunable pipeline settings for chunking, retrieval, and models.

    Attributes:
        chunk_size: Maximum number of characters (or tokens, depending
            on the chunker implementation) per document chunk.
        chunk_overlap: Number of characters (or tokens) of overlap
            between consecutive chunks.
        embedding_model: Identifier of the embedding model used to
            vectorize chunks and queries.
        vector_database: Identifier of the vector database backend
            (e.g. ``"chromadb"``, ``"faiss"``, ``"qdrant"``).
        graph_database: Identifier of the graph database backend
            (e.g. ``"neo4j"``, ``"networkx"``).
        llm_model: Identifier of the large language model used for
            generation and entity/keyword extraction.
        top_k_retrieval: Number of chunks/entities retrieved per query.
        keyword_count: Number of keywords extracted per document/chunk.
    """

    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    vector_database: str
    graph_database: str
    llm_model: str
    top_k_retrieval: int
    keyword_count: int

    def validate(self) -> None:
        """Validates internal consistency of the pipeline settings.

        Raises:
            ConfigurationError: If any setting is out of its valid
                range, such as a non-positive chunk size or an overlap
                greater than or equal to the chunk size.
        """
        if self.chunk_size <= 0:
            raise ConfigurationError(
                f"chunk_size must be positive, got {self.chunk_size}."
            )
        if self.chunk_overlap < 0:
            raise ConfigurationError(
                f"chunk_overlap must be non-negative, got {self.chunk_overlap}."
            )
        if self.chunk_overlap >= self.chunk_size:
            raise ConfigurationError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})."
            )
        if self.top_k_retrieval <= 0:
            raise ConfigurationError(
                f"top_k_retrieval must be positive, got {self.top_k_retrieval}."
            )
        if self.keyword_count <= 0:
            raise ConfigurationError(
                f"keyword_count must be positive, got {self.keyword_count}."
            )
        if not self.embedding_model:
            raise ConfigurationError("embedding_model must not be empty.")
        if not self.vector_database:
            raise ConfigurationError("vector_database must not be empty.")
        if not self.graph_database:
            raise ConfigurationError("graph_database must not be empty.")
        if not self.llm_model:
            raise ConfigurationError("llm_model must not be empty.")


@dataclass(frozen=True)
class Config:
    """Top-level, reusable configuration for the Document GraphRAG system.

    A single instance of this class is created at module import time
    (``CONFIG``) and is intended to be imported and shared by every
    module in the project, avoiding duplicated environment parsing or
    inconsistent path definitions.

    Attributes:
        paths: Filesystem paths used throughout the pipeline.
        settings: Tunable pipeline settings.
    """

    paths: ProjectPaths
    settings: PipelineSettings

    @staticmethod
    def load(project_root: Path | None = None) -> "Config":
        """Builds a fully validated ``Config`` instance.

        Loads environment variables from a ``.env`` file (if present),
        resolves all project paths relative to ``project_root``, parses
        pipeline settings from the environment (falling back to
        defaults), validates them, and ensures all data directories
        exist on disk.

        Args:
            project_root: The root directory of the project. Defaults
                to the parent directory of this file.

        Returns:
            A fully constructed and validated ``Config`` instance.

        Raises:
            ConfigurationError: If any environment variable is invalid,
                any setting fails validation, or a required directory
                cannot be created.
        """
        _load_environment_variables()

        resolved_root = (
            project_root.resolve() if project_root is not None
            else Path(__file__).resolve().parent
        )

        data_dir = resolved_root / "data"
        paths = ProjectPaths(
            project_root=resolved_root,
            data_dir=data_dir,
            documents_dir=data_dir / "documents",
            processed_dir=data_dir / "processed",
            chunks_dir=data_dir / "chunks",
            embeddings_dir=data_dir / "embeddings",
            keywords_dir=data_dir / "keywords",
        )
        paths.ensure_exist()

        settings = PipelineSettings(
            chunk_size=_get_int_env("CHUNK_SIZE", 1000),
            chunk_overlap=_get_int_env("CHUNK_OVERLAP", 200),
            embedding_model=_get_str_env(
                "EMBEDDING_MODEL", "sentence-transformers/all-mpnet-base-v2"
            ),
            vector_database=_get_str_env("VECTOR_DATABASE", "chromadb"),
            graph_database=_get_str_env("GRAPH_DATABASE", "networkx"),
            llm_model=_get_str_env("LLM_MODEL", "claude-sonnet-4-6"),
            top_k_retrieval=_get_int_env("TOP_K_RETRIEVAL", 5),
            keyword_count=_get_int_env("KEYWORD_COUNT", 10),
        )
        settings.validate()

        _LOGGER.info(
            "Configuration loaded: project_root='%s', chunk_size=%d, "
            "chunk_overlap=%d, embedding_model='%s', vector_database='%s', "
            "graph_database='%s', llm_model='%s', top_k_retrieval=%d, "
            "keyword_count=%d",
            paths.project_root,
            settings.chunk_size,
            settings.chunk_overlap,
            settings.embedding_model,
            settings.vector_database,
            settings.graph_database,
            settings.llm_model,
            settings.top_k_retrieval,
            settings.keyword_count,
        )

        return Config(paths=paths, settings=settings)


try:
    CONFIG: Config = Config.load()
except ConfigurationError as exc:
    _LOGGER.error("Failed to initialize project configuration: %s", exc)
    raise