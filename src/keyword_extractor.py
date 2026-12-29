
"""YAKE keyword extraction module for Document GraphRAG."""

import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import yake


def _configure_logging() -> logging.Logger:
    logger = logging.getLogger("document_graphrag.keyword_extractor")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
        logger.propagate = False

    return logger


_LOGGER = _configure_logging()


class ChunkFileNotFoundError(Exception):
    """Raised when chunk files cannot be found."""


class ChunkFileFormatError(Exception):
    """Raised when a chunk JSON file has an invalid format."""


class KeywordModelError(Exception):
    """Raised when YAKE keyword extraction fails."""


class KeywordSaveError(Exception):
    """Raised when keyword results cannot be saved."""


@dataclass(frozen=True)
class Keyword:
    """Represents an extracted keyword and its relevance score."""

    text: str
    score: float


@dataclass(frozen=True)
class ChunkKeywords:
    """Stores keywords extracted from one document chunk."""

    chunk_id: int
    keywords: list[Keyword]


class KeywordExtractor:
    """Extract keywords from document chunks using YAKE."""

    CHUNK_FILE_GLOB = "*.json"
    OUTPUT_SUFFIX = ".json"
    OUTPUT_ENCODING = "utf-8"
    DEFAULT_LANGUAGE = "en"
    DEFAULT_NGRAM_SIZE = 2
    DEFAULT_DEDUPLICATION_THRESHOLD = 0.8
    DEFAULT_WINDOW_SIZE = 1

    def __init__(
        self,
        chunks_dir: Path = Path("data/chunks"),
        keywords_dir: Path = Path("data/keywords"),
        keyword_count: int = 10,
        language: str = DEFAULT_LANGUAGE,
        max_ngram_size: int = DEFAULT_NGRAM_SIZE,
        deduplication_threshold: float = DEFAULT_DEDUPLICATION_THRESHOLD,
        window_size: int = DEFAULT_WINDOW_SIZE,
    ) -> None:

        if keyword_count <= 0:
            raise KeywordModelError(
                "keyword_count must be greater than zero."
            )

        if max_ngram_size <= 0:
            raise KeywordModelError(
                "max_ngram_size must be greater than zero."
            )

        self.chunks_dir = Path(chunks_dir)
        self.keywords_dir = Path(keywords_dir)
        self.keyword_count = keyword_count
        self.language = language
        self.max_ngram_size = max_ngram_size
        self.deduplication_threshold = deduplication_threshold
        self.window_size = window_size

        try:
            self._model = yake.KeywordExtractor(
                lan=self.language,
                n=self.max_ngram_size,
                dedupLim=self.deduplication_threshold,
                top=self.keyword_count,
                windowsSize=self.window_size,
            )
        except Exception as exc:
            raise KeywordModelError(
                f"Failed to initialize YAKE: {exc}"
            ) from exc

        _LOGGER.info("YAKE keyword extractor initialized successfully.")

    def list_chunk_files(self) -> list[Path]:
        """Find all chunk JSON files."""

        if not self.chunks_dir.exists():
            raise ChunkFileNotFoundError(
                f"Chunks directory '{self.chunks_dir}' does not exist."
            )

        if not self.chunks_dir.is_dir():
            raise ChunkFileNotFoundError(
                f"'{self.chunks_dir}' is not a directory."
            )

        chunk_files = sorted(
            self.chunks_dir.glob(self.CHUNK_FILE_GLOB)
        )

        if not chunk_files:
            raise ChunkFileNotFoundError(
                f"No JSON chunk files found in '{self.chunks_dir}'."
            )

        _LOGGER.info(
            "Discovered %d chunk file(s).",
            len(chunk_files),
        )

        return chunk_files

    def load_chunk_file(
        self,
        chunk_file_path: Path,
    ) -> tuple[str, list[dict]]:
        """Load and validate one chunk JSON file."""

        if not chunk_file_path.exists():
            raise ChunkFileNotFoundError(
                f"Chunk file '{chunk_file_path}' does not exist."
            )

        try:
            payload = json.loads(
                chunk_file_path.read_text(
                    encoding=self.OUTPUT_ENCODING
                )
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise ChunkFileFormatError(
                f"Cannot read chunk file '{chunk_file_path}': {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise ChunkFileFormatError(
                "Chunk JSON must contain an object."
            )

        document_name = payload.get("document_name")
        chunk_records = payload.get("chunks")

        if not isinstance(document_name, str) or not document_name:
            raise ChunkFileFormatError(
                "Missing valid document_name."
            )

        if not isinstance(chunk_records, list) or not chunk_records:
            raise ChunkFileFormatError(
                "Missing valid, non-empty chunks list."
            )

        return document_name, chunk_records

    def extract_keywords_for_chunk(
        self,
        chunk_text: str,
    ) -> list[Keyword]:
        """Extract keywords from one chunk using YAKE."""

        if not isinstance(chunk_text, str) or not chunk_text.strip():
            raise KeywordModelError(
                "Cannot extract keywords from empty text."
            )

        try:
            raw_keywords = self._model.extract_keywords(chunk_text)
        except Exception as exc:
            raise KeywordModelError(
                f"YAKE keyword extraction failed: {exc}"
            ) from exc

        keywords = []

        for keyword_text, yake_score in raw_keywords:
            # YAKE uses lower scores for more important keywords.
            # Convert the score so higher values mean greater relevance,
            # preserving compatibility with the previous output format.
            relevance_score = 1.0 / (1.0 + float(yake_score))

            keywords.append(
                Keyword(
                    text=str(keyword_text),
                    score=relevance_score,
                )
            )

        return keywords

    def extract_keywords_for_document(
        self,
        chunk_records: list[dict],
    ) -> list[ChunkKeywords]:
        """Extract keywords for every chunk in a document."""

        results = []

        for chunk_record in chunk_records:

            if not isinstance(chunk_record, dict):
                raise ChunkFileFormatError(
                    "Each chunk record must be a JSON object."
                )

            chunk_id = chunk_record.get("chunk_id")
            chunk_text = chunk_record.get("text")

            if not isinstance(chunk_id, int):
                raise ChunkFileFormatError(
                    f"Invalid chunk_id: {chunk_id!r}"
                )

            if not isinstance(chunk_text, str):
                raise ChunkFileFormatError(
                    f"Invalid text for chunk {chunk_id}."
                )

            keywords = self.extract_keywords_for_chunk(chunk_text)

            results.append(
                ChunkKeywords(
                    chunk_id=chunk_id,
                    keywords=keywords,
                )
            )

        _LOGGER.info(
            "Extracted keywords for %d chunks.",
            len(results),
        )

        return results

    def save_keywords(
        self,
        document_name: str,
        chunk_keywords: list[ChunkKeywords],
    ) -> Path:
        """Save keyword results in the existing JSON structure."""

        try:
            self.keywords_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            output_path = (
                self.keywords_dir /
                f"{document_name}{self.OUTPUT_SUFFIX}"
            )

            payload = {
                "document_name": document_name,
                "model_name": "YAKE",
                "keyword_extractor": "YAKE",
                "keyword_count": self.keyword_count,
                "language": self.language,
                "max_ngram_size": self.max_ngram_size,
                "deduplication_threshold": (
                    self.deduplication_threshold
                ),
                "chunks": [
                    {
                        "chunk_id": entry.chunk_id,
                        "keywords": [
                            asdict(keyword)
                            for keyword in entry.keywords
                        ],
                    }
                    for entry in chunk_keywords
                ],
            }

            serialized_payload = json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
            )

            output_path.write_text(
                serialized_payload,
                encoding=self.OUTPUT_ENCODING,
            )

        except (OSError, TypeError, ValueError) as exc:
            raise KeywordSaveError(
                f"Failed to save keyword results: {exc}"
            ) from exc

        _LOGGER.info(
            "Saved keywords for %d chunks to '%s'.",
            len(chunk_keywords),
            output_path,
        )

        return output_path

    def process_chunk_file(
        self,
        chunk_file_path: Path,
    ) -> Path:
        """Process one chunk file."""

        document_name, chunk_records = self.load_chunk_file(
            chunk_file_path
        )

        chunk_keywords = self.extract_keywords_for_document(
            chunk_records
        )

        return self.save_keywords(
            document_name,
            chunk_keywords,
        )

    def process_all_chunks(self) -> list[Path]:
        """Process all available chunk files."""

        chunk_files = self.list_chunk_files()
        output_paths = []

        for chunk_file_path in chunk_files:
            _LOGGER.info(
                "Processing: %s",
                chunk_file_path.name,
            )

            output_path = self.process_chunk_file(
                chunk_file_path
            )

            output_paths.append(output_path)

        _LOGGER.info(
            "Keyword extraction completed for %d document(s).",
            len(output_paths),
        )

        return output_paths


def main() -> int:
    """Run the YAKE keyword extraction pipeline."""

    try:
        extractor = KeywordExtractor()
        output_paths = extractor.process_all_chunks()

    except (
        ChunkFileNotFoundError,
        ChunkFileFormatError,
        KeywordModelError,
        KeywordSaveError,
    ) as exc:

        _LOGGER.error(
            "Keyword extraction failed: %s",
            exc,
        )

        return 1

    _LOGGER.info(
        "Keyword extraction successful: %s",
        ", ".join(str(path) for path in output_paths),
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
