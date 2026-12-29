
"""text_cleaner.py

Cleans and normalizes raw extracted text for the Document GraphRAG
pipeline.

This module's sole responsibility is normalizing whitespace and
removing extraneous blank lines and spacing from raw text (typically
produced by ``text_extractor.py``), while preserving paragraph
structure. It performs no chunking, embedding generation, keyword
extraction, or graph construction — those responsibilities belong to
later pipeline stages.
"""

import logging
import re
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
    logger = logging.getLogger("document_graphrag.text_cleaner")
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


class TextCleaningError(Exception):
    """Raised when the provided input cannot be cleaned.

    This indicates that the input was not a string, or that an
    unexpected error occurred while applying normalization rules.
    """


class TextCleaner:
    """Normalizes whitespace in raw extracted text.

    ``TextCleaner`` collapses runs of horizontal whitespace, trims
    trailing whitespace from each line, and collapses excessive blank
    lines, while preserving the paragraph boundaries (single blank
    lines) present in the original text. It performs no chunking,
    embedding, keyword extraction, or graph-related processing.

    Attributes:
        max_consecutive_newlines: The maximum number of consecutive
            newline characters permitted between paragraphs after
            cleaning. A value of ``2`` preserves single blank lines
            between paragraphs while collapsing three or more.
    """

    _HORIZONTAL_WHITESPACE_PATTERN = re.compile(r"[ \t\u00a0]+")
    _TRAILING_WHITESPACE_PATTERN = re.compile(r"[ \t]+\n")
    _CARRIAGE_RETURN_PATTERN = re.compile(r"\r\n?")

    def __init__(self, max_consecutive_newlines: int = 2) -> None:
        """Initializes the TextCleaner.

        Args:
            max_consecutive_newlines: The maximum number of consecutive
                newline characters to preserve between paragraphs.
                Must be at least ``1``.

        Raises:
            TextCleaningError: If ``max_consecutive_newlines`` is less
                than ``1``.
        """
        if max_consecutive_newlines < 1:
            raise TextCleaningError(
                "max_consecutive_newlines must be at least 1, got "
                f"{max_consecutive_newlines}."
            )
        self.max_consecutive_newlines: int = max_consecutive_newlines
        self._excess_newline_pattern = re.compile(
            r"\n{" + str(max_consecutive_newlines + 1) + r",}"
        )

    def clean(self, raw_text: str) -> str:
        """Cleans and normalizes raw text.

        Applies the following transformations, in order:

        1. Normalizes all line endings to ``\\n``.
        2. Collapses runs of spaces/tabs/non-breaking spaces into a
           single space.
        3. Strips trailing horizontal whitespace from each line.
        4. Collapses runs of more than ``max_consecutive_newlines``
           newlines down to exactly ``max_consecutive_newlines``,
           preserving paragraph breaks.
        5. Strips leading/trailing whitespace from the overall text.

        Args:
            raw_text: The raw text to clean, typically produced by a
                text extraction stage.

        Returns:
            The cleaned, whitespace-normalized text with paragraph
            structure preserved.

        Raises:
            TextCleaningError: If ``raw_text`` is not a string, or if
                an unexpected error occurs while applying normalization
                rules.
        """
        if not isinstance(raw_text, str):
            raise TextCleaningError(
                f"Expected a string for 'raw_text', got {type(raw_text).__name__}."
            )

        if not raw_text.strip():
            _LOGGER.warning("Input text is empty or whitespace-only after cleaning.")
            return ""

        try:
            normalized_text = self._CARRIAGE_RETURN_PATTERN.sub("\n", raw_text)
            normalized_text = self._HORIZONTAL_WHITESPACE_PATTERN.sub(
                " ", normalized_text
            )
            normalized_text = self._TRAILING_WHITESPACE_PATTERN.sub(
                "\n", normalized_text
            )
            normalized_text = self._excess_newline_pattern.sub(
                "\n" * self.max_consecutive_newlines, normalized_text
            )
            cleaned_text = normalized_text.strip()
        except re.error as exc:
            raise TextCleaningError(f"Failed to clean text: {exc}") from exc

        _LOGGER.info(
            "Cleaned text: %d character(s) -> %d character(s).",
            len(raw_text),
            len(cleaned_text),
        )
        return cleaned_text


def _run_manual_test(input_path: Path) -> int:
    """Runs a manual cleaning test against a single text file.

    Reads ``input_path``, cleans its contents using ``TextCleaner``,
    and logs a preview of the result. Intended for ad hoc verification
    when this module is executed directly.

    Args:
        input_path: Path to a UTF-8 encoded text file to clean.

    Returns:
        Process exit code: ``0`` on success, ``1`` on failure.
    """
    if not input_path.exists():
        _LOGGER.error("Input file '%s' does not exist.", input_path)
        return 1
    if not input_path.is_file():
        _LOGGER.error("Input path '%s' is not a regular file.", input_path)
        return 1

    try:
        raw_text = input_path.read_text(encoding="utf-8")
    except OSError as exc:
        _LOGGER.error("Failed to read '%s': %s", input_path, exc)
        return 1
    except UnicodeDecodeError as exc:
        _LOGGER.error("Failed to decode '%s' as UTF-8: %s", input_path, exc)
        return 1

    cleaner = TextCleaner()

    try:
        cleaned_text = cleaner.clean(raw_text)
    except TextCleaningError as exc:
        _LOGGER.error("Text cleaning failed for '%s': %s", input_path, exc)
        return 1

    preview_length = 500
    preview_text = cleaned_text[:preview_length]
    truncated_marker = "..." if len(cleaned_text) > preview_length else ""

    _LOGGER.info(
        "Cleaning succeeded for '%s': %d character(s) total.",
        input_path,
        len(cleaned_text),
    )
    _LOGGER.info("Preview:\n%s%s", preview_text, truncated_marker)
    return 0


def main() -> int:
    """Entry point for manually testing text cleaning.

    Expects a single command-line argument: the path to a UTF-8 text
    file whose contents should be cleaned.

    Returns:
        Process exit code: ``0`` on success, ``1`` on failure or
        invalid usage.
    """
    if len(sys.argv) != 2:
        _LOGGER.error("Usage: python text_cleaner.py <path_to_text_file>")
        return 1

    input_path = Path(sys.argv[1])
    return _run_manual_test(input_path)


if __name__ == "__main__":
    sys.exit(main())
