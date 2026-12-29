

"""text_extractor.py

Extracts raw text from PDF documents for the Document GraphRAG pipeline.

This module's primary responsibility is opening PDF files and
extracting their textual content using PyMuPDF (fitz). As a
convenience, it also persists each extraction result as a UTF-8 text
file under ``data/processed/`` so downstream stages can reuse it
without re-parsing the PDF. It performs no chunking, embedding
generation, keyword extraction, or graph construction — those
responsibilities belong to later pipeline stages.
"""

import logging
import sys
from pathlib import Path

import fitz


def _configure_logging() -> logging.Logger:
    """Configures and returns the module-level logger.

    Sets up a stream handler writing to stdout with a timestamped,
    leveled log format. Safe to call multiple times; handlers are only
    added once per logger instance.

    Returns:
        A configured ``logging.Logger`` named after this module.
    """
    logger = logging.getLogger("document_graphrag.text_extractor")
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


class PDFOpenError(Exception):
    """Raised when a PDF file cannot be opened for reading.

    This indicates that the file is missing, corrupted, encrypted
    without a usable password, or otherwise unreadable by PyMuPDF.
    """


class PDFTextExtractionError(Exception):
    """Raised when text cannot be extracted from an opened PDF.

    This indicates a failure while iterating over pages or retrieving
    page text, or that the document yielded no extractable text.
    """


class ProcessedTextSaveError(Exception):
    """Raised when extracted text cannot be persisted to disk.

    This indicates a failure to create the processed-output directory
    or to write the extracted text to its destination ``.txt`` file.
    """


class PDFTextExtractor:
    """Extracts text content from PDF files using PyMuPDF (fitz).

    ``PDFTextExtractor`` opens a PDF file and concatenates the text of
    every page into a single string. After a successful extraction, it
    also saves that text as a UTF-8 ``.txt`` file inside the configured
    processed-output directory, using the source PDF's filename stem.
    It does not chunk, embed, extract keywords from, or otherwise
    interpret the extracted text.

    Attributes:
        processed_dir: Directory where extracted text files are saved.
    """

    PAGE_SEPARATOR: str = "\n\n"
    OUTPUT_SUFFIX: str = ".txt"
    OUTPUT_ENCODING: str = "utf-8"

    def __init__(self, processed_dir: Path = Path("data/processed")) -> None:
        """Initializes the PDFTextExtractor.

        Args:
            processed_dir: Directory in which extracted text files are
                saved. Defaults to ``data/processed`` relative to the
                current working directory.
        """
        self.processed_dir: Path = processed_dir

    def extract_text(self, pdf_path: Path) -> str:
        """Extracts text from a PDF file and saves it to disk.

        Opens ``pdf_path`` with PyMuPDF, reads the text of every page in
        order, and joins the per-page text with a blank-line separator.
        On success, the extracted text is also written as a UTF-8
        ``.txt`` file inside ``processed_dir``, named after the PDF's
        filename stem (e.g. ``document.pdf`` -> ``document.txt``).

        Args:
            pdf_path: Path to the PDF file to extract text from.

        Returns:
            The full extracted text of the document, with page texts
            separated by a blank line.

        Raises:
            PDFOpenError: If the file does not exist, is not a file, or
                cannot be opened as a valid PDF document.
            PDFTextExtractionError: If an error occurs while extracting
                text from one or more pages, or if the document contains
                no extractable text.
            ProcessedTextSaveError: If the extracted text cannot be
                written to the processed-output directory.
        """
        document = self._open_document(pdf_path)

        try:
            page_texts: list[str] = []
            try:
                page_count = document.page_count
            except Exception as exc:
                raise PDFTextExtractionError(
                    f"Failed to determine page count for '{pdf_path}': {exc}"
                ) from exc

            for page_index in range(page_count):
                try:
                    page = document.load_page(page_index)
                    page_text = page.get_text("text")
                except Exception as exc:
                    raise PDFTextExtractionError(
                        f"Failed to extract text from page {page_index} of "
                        f"'{pdf_path}': {exc}"
                    ) from exc
                page_texts.append(page_text.strip())

            extracted_text = self.PAGE_SEPARATOR.join(
                text for text in page_texts if text
            ).strip()

            if not extracted_text:
                raise PDFTextExtractionError(
                    f"No extractable text found in PDF '{pdf_path}'."
                )

            _LOGGER.info(
                "Extracted text from '%s': %d page(s), %d character(s).",
                pdf_path,
                page_count,
                len(extracted_text),
            )
        finally:
            document.close()

        self._save_processed_text(pdf_path, extracted_text)
        return extracted_text

    def _open_document(self, pdf_path: Path) -> fitz.Document:
        """Opens a PDF file as a PyMuPDF ``Document``.

        Args:
            pdf_path: Path to the PDF file to open.

        Returns:
            An open ``fitz.Document`` instance.

        Raises:
            PDFOpenError: If ``pdf_path`` does not exist, is not a
                regular file, or cannot be opened by PyMuPDF (e.g. it
                is corrupted or not a valid PDF).
        """
        if not pdf_path.exists():
            raise PDFOpenError(f"PDF file '{pdf_path}' does not exist.")
        if not pdf_path.is_file():
            raise PDFOpenError(f"PDF path '{pdf_path}' is not a regular file.")

        try:
            document = fitz.open(pdf_path)
        except Exception as exc:
            raise PDFOpenError(f"Failed to open PDF '{pdf_path}': {exc}") from exc

        if document.is_encrypted and not document.authenticate(""):
            document.close()
            raise PDFOpenError(
                f"PDF '{pdf_path}' is encrypted and could not be opened "
                f"without a password."
            )

        return document

    def _save_processed_text(self, pdf_path: Path, extracted_text: str) -> Path:
        """Saves extracted text to a UTF-8 ``.txt`` file.

        Creates ``processed_dir`` if it does not already exist, then
        writes ``extracted_text`` to a file named after ``pdf_path``'s
        filename stem inside that directory.

        Args:
            pdf_path: The source PDF path whose stem determines the
                output filename.
            extracted_text: The text content to write.

        Returns:
            The ``Path`` of the written output file.

        Raises:
            ProcessedTextSaveError: If the processed directory cannot
                be created, or if the output file cannot be written.
        """
        try:
            self.processed_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ProcessedTextSaveError(
                f"Failed to create processed directory '{self.processed_dir}': {exc}"
            ) from exc

        output_path = self.processed_dir / f"{pdf_path.stem}{self.OUTPUT_SUFFIX}"

        try:
            output_path.write_text(extracted_text, encoding=self.OUTPUT_ENCODING)
        except OSError as exc:
            raise ProcessedTextSaveError(
                f"Failed to write processed text file '{output_path}': {exc}"
            ) from exc

        _LOGGER.info(
            "Saved processed text for '%s' to '%s' (%d character(s)).",
            pdf_path,
            output_path,
            len(extracted_text),
        )
        return output_path


def _run_manual_test(pdf_path: Path) -> int:
    """Runs a manual extraction test against a single PDF file.

    Extracts text from ``pdf_path`` using ``PDFTextExtractor`` (which
    also saves the result under ``data/processed/``) and logs a preview
    of the result. Intended for ad hoc verification when this module is
    executed directly.

    Args:
        pdf_path: Path to the PDF file to test extraction against.

    Returns:
        Process exit code: ``0`` on success, ``1`` on failure.
    """
    extractor = PDFTextExtractor()

    try:
        extracted_text = extractor.extract_text(pdf_path)
    except (PDFOpenError, PDFTextExtractionError, ProcessedTextSaveError) as exc:
        _LOGGER.error("Text extraction failed for '%s': %s", pdf_path, exc)
        return 1

    preview_length = 500
    preview_text = extracted_text[:preview_length]
    truncated_marker = "..." if len(extracted_text) > preview_length else ""

    _LOGGER.info(
        "Extraction succeeded for '%s': %d character(s) total.",
        pdf_path,
        len(extracted_text),
    )
    _LOGGER.info("Preview:\n%s%s", preview_text, truncated_marker)
    return 0


def main() -> int:
    """Entry point for manually testing PDF text extraction.

    Expects a single command-line argument: the path to a PDF file to
    extract text from.

    Returns:
        Process exit code: ``0`` on success, ``1`` on failure or
        invalid usage.
    """
    if len(sys.argv) != 2:
        _LOGGER.error("Usage: python text_extractor.py <path_to_pdf>")
        return 1

    pdf_path = Path(sys.argv[1])
    return _run_manual_test(pdf_path)


if __name__ == "__main__":
    sys.exit(main())
