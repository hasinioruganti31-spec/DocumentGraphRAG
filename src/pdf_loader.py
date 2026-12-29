"""pdf_loader.py

Discovers PDF documents on disk for the Document GraphRAG pipeline.

This module's sole responsibility is locating PDF files within the
project's ``data/documents/`` directory. It performs no text
extraction, chunking, embedding generation, or graph construction —
those responsibilities belong to later pipeline stages.
"""

import logging
import sys
from pathlib import Path


def _configure_logging() -> logging.Logger:
    """Configures and returns the module-level logger.

    Sets up a stream handler writing to stdout with a timestamped,
    leveled log format. Safe to call multiple times; handlers are only
    added once per logger instance.

    Returns:
        A configured ``logging.Logger`` named after this module.
    """
    logger = logging.getLogger("document_graphrag.pdf_loader")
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


class DocumentsDirectoryNotFoundError(Exception):
    """Raised when the configured documents directory does not exist.

    This indicates that the expected ``data/documents/`` directory is
    missing from disk, so no PDF discovery can be performed.
    """


class NoPDFDocumentsFoundError(Exception):
    """Raised when the documents directory contains no PDF files.

    This indicates that the ``data/documents/`` directory exists but
    does not contain any files with a ``.pdf`` extension.
    """


class PDFLoader:
    """Discovers PDF files within a documents directory.

    ``PDFLoader`` is responsible only for locating ``.pdf`` files on
    disk and returning their paths. It does not open, parse, or read
    the contents of any file.

    Attributes:
        documents_dir: The directory to search for PDF files.
    """

    PDF_SUFFIX: str = ".pdf"

    def __init__(self, documents_dir: Path) -> None:
        """Initializes the PDFLoader.

        Args:
            documents_dir: Path to the directory containing candidate
                PDF documents.
        """
        self.documents_dir: Path = documents_dir

    def load(self) -> list[Path]:
        """Locates all PDF files directly within ``documents_dir``.

        Non-PDF files are ignored. Files are matched case-insensitively
        on the ``.pdf`` extension (e.g. ``.PDF`` is also accepted).
        Subdirectories are not traversed.

        Returns:
            A sorted list of ``Path`` objects, one per discovered PDF
            file.

        Raises:
            DocumentsDirectoryNotFoundError: If ``documents_dir`` does
                not exist or is not a directory.
            NoPDFDocumentsFoundError: If ``documents_dir`` exists but
                contains no PDF files.
        """
        self._validate_documents_directory()

        try:
            candidate_entries = list(self.documents_dir.iterdir())
        except OSError as exc:
            raise DocumentsDirectoryNotFoundError(
                f"Failed to read documents directory '{self.documents_dir}': {exc}"
            ) from exc

        pdf_paths = sorted(
            entry
            for entry in candidate_entries
            if entry.is_file() and entry.suffix.lower() == self.PDF_SUFFIX
        )

        if not pdf_paths:
            raise NoPDFDocumentsFoundError(
                f"No PDF files found in documents directory "
                f"'{self.documents_dir}'."
            )

        _LOGGER.info(
            "Discovered %d PDF file(s) in '%s'.",
            len(pdf_paths),
            self.documents_dir,
        )
        for pdf_path in pdf_paths:
            _LOGGER.debug("Found PDF: '%s'", pdf_path)

        return pdf_paths

    def _validate_documents_directory(self) -> None:
        """Validates that the documents directory exists and is usable.

        Raises:
            DocumentsDirectoryNotFoundError: If ``documents_dir`` does
                not exist, or exists but is not a directory.
        """
        if not self.documents_dir.exists():
            raise DocumentsDirectoryNotFoundError(
                f"Documents directory '{self.documents_dir}' does not exist."
            )
        if not self.documents_dir.is_dir():
            raise DocumentsDirectoryNotFoundError(
                f"Documents path '{self.documents_dir}' is not a directory."
            )
        
        
if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    documents_path = project_root / "data" / "documents"

    loader = PDFLoader(documents_path)

    try:
        pdf_files = loader.load()

        print("\nPDF Files Found:")
        for pdf in pdf_files:
            print(f"- {pdf.name}")

    except Exception as e:
        print(f"Error: {e}")