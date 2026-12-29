"""create_data_structure.py

Initializes the complete directory structure required for the Document
GraphRAG pipeline. This script is idempotent: it can be run multiple
times without side effects, and will not overwrite or delete any
existing data.

Directory layout created:
    data/
    ├── documents/    Raw source documents (input corpus)
    ├── processed/    Cleaned/normalized document text
    ├── chunks/       Document chunks produced by the chunking stage
    ├── embeddings/   Vector embeddings for chunks/entities
    └── keywords/     Extracted keywords/entities per document
"""

import logging
import sys
from pathlib import Path


class DataDirectoryInitializationError(Exception):
    """Raised when the data directory structure cannot be created.

    This exception wraps any underlying OS-level or permission errors
    encountered while creating the required directory tree, providing
    a single, well-defined error type for callers to handle.
    """


class DataStructureInitializer:
    """Creates and validates the on-disk data directory structure.

    This class is responsible for ensuring that the root data directory
    and all required subdirectories exist before any downstream pipeline
    stage (document ingestion, processing, chunking, embedding, or
    keyword extraction) attempts to read from or write to them.

    Attributes:
        root_dir: The root path under which the ``data`` directory tree
            is created.
        data_dir: The resolved path to the top-level ``data`` directory.
        subdirectories: The names of the required subdirectories inside
            ``data_dir``.
    """

    REQUIRED_SUBDIRECTORIES: tuple[str, ...] = (
        "documents",
        "processed",
        "chunks",
        "embeddings",
        "keywords",
    )

    def __init__(self, root_dir: Path, logger: logging.Logger) -> None:
        """Initializes the DataStructureInitializer.

        Args:
            root_dir: The directory under which the ``data`` folder tree
                should be created. Typically the project root.
            logger: A configured ``logging.Logger`` instance used to
                report progress and errors.

        Raises:
            DataDirectoryInitializationError: If ``root_dir`` exists but
                is not a directory.
        """
        self._logger = logger
        self.root_dir = root_dir.resolve()

        if self.root_dir.exists() and not self.root_dir.is_dir():
            raise DataDirectoryInitializationError(
                f"Root path '{self.root_dir}' exists but is not a directory."
            )

        self.data_dir = self.root_dir / "data"
        self.subdirectories: tuple[str, ...] = self.REQUIRED_SUBDIRECTORIES

    def create(self) -> list[Path]:
        """Creates the root data directory and all required subdirectories.

        Existing directories are left untouched (no data is overwritten
        or deleted). Missing directories, including any missing parent
        directories, are created.

        Returns:
            A list of resolved ``Path`` objects for every subdirectory
            that now exists under ``data_dir``, in the order defined by
            ``REQUIRED_SUBDIRECTORIES``.

        Raises:
            DataDirectoryInitializationError: If any directory cannot be
                created due to an OS-level error, such as insufficient
                permissions or a name collision with a non-directory
                file.
        """
        try:
            self._create_directory(self.data_dir)
        except OSError as exc:
            raise DataDirectoryInitializationError(
                f"Failed to create root data directory '{self.data_dir}': {exc}"
            ) from exc

        created_paths: list[Path] = []
        for subdirectory_name in self.subdirectories:
            subdirectory_path = self.data_dir / subdirectory_name
            try:
                self._create_directory(subdirectory_path)
            except OSError as exc:
                raise DataDirectoryInitializationError(
                    f"Failed to create subdirectory '{subdirectory_path}': {exc}"
                ) from exc
            created_paths.append(subdirectory_path)

        self._logger.info(
            "Data directory structure ready at '%s' with subdirectories: %s",
            self.data_dir,
            ", ".join(self.subdirectories),
        )
        return created_paths

    def _create_directory(self, directory_path: Path) -> None:
        """Creates a single directory, including any missing parents.

        Args:
            directory_path: The directory to create.

        Raises:
            OSError: If the directory cannot be created and does not
                already exist as a valid directory.
        """
        if directory_path.exists():
            if not directory_path.is_dir():
                raise OSError(
                    f"Path '{directory_path}' exists and is not a directory."
                )
            self._logger.debug(
                "Directory already exists, skipping: '%s'", directory_path
            )
            return

        directory_path.mkdir(parents=True, exist_ok=True)
        self._logger.debug("Created directory: '%s'", directory_path)

    def verify(self) -> bool:
        """Verifies that the data directory and all subdirectories exist.

        Returns:
            ``True`` if ``data_dir`` and every required subdirectory
            exist and are directories, ``False`` otherwise.
        """
        if not self.data_dir.is_dir():
            self._logger.warning(
                "Verification failed: data directory '%s' does not exist.",
                self.data_dir,
            )
            return False

        for subdirectory_name in self.subdirectories:
            subdirectory_path = self.data_dir / subdirectory_name
            if not subdirectory_path.is_dir():
                self._logger.warning(
                    "Verification failed: subdirectory '%s' does not exist.",
                    subdirectory_path,
                )
                return False

        self._logger.info("Verification succeeded for '%s'.", self.data_dir)
        return True


def configure_logging() -> logging.Logger:
    """Configures and returns the module-level logger.

    Sets up a stream handler writing to stdout with a timestamped,
    leveled log format. Safe to call multiple times; handlers are only
    added once per logger instance.

    Returns:
        A configured ``logging.Logger`` named after this module.
    """
    logger = logging.getLogger("create_data_structure")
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


def main() -> int:
    """Entry point for creating the Document GraphRAG data directory tree.

    Determines the project root as the directory containing this script,
    initializes the required ``data`` directory structure, and verifies
    that creation succeeded.

    Returns:
        Process exit code: ``0`` on success, ``1`` on failure.
    """
    logger = configure_logging()
    project_root = Path(__file__).resolve().parent

    try:
        initializer = DataStructureInitializer(root_dir=project_root, logger=logger)
        initializer.create()
    except DataDirectoryInitializationError as exc:
        logger.error("Data structure initialization failed: %s", exc)
        return 1

    if not initializer.verify():
        logger.error("Post-creation verification failed for '%s'.", initializer.data_dir)
        return 1

    logger.info("Document GraphRAG data structure initialized successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())