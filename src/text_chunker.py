
"""Page-aware overlapping text chunking for DocumentGraphRAG."""

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

LOGGER = logging.getLogger("document_graphrag.text_chunker")


class TextChunkingError(Exception):
    pass


class ChunkSaveError(Exception):
    pass


@dataclass(frozen=True)
class TextChunk:
    chunk_id: int
    text: str
    start_offset: int
    end_offset: int
    document_id: str = ""
    page_numbers: list = field(default_factory=list)


class TextChunker:
    OUTPUT_SUFFIX = ".json"

    def __init__(
        self,
        chunk_size=1000,
        chunk_overlap=200,
        chunks_dir=Path("data/chunks")
    ):
        if chunk_size <= 0:
            raise TextChunkingError("chunk_size must be positive.")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise TextChunkingError(
                "chunk_overlap must be non-negative and smaller "
                "than chunk_size."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks_dir = Path(chunks_dir)

    def chunk_text(self, text):
        """Original text chunking method, retained for compatibility."""

        if not isinstance(text, str) or not text.strip():
            raise TextChunkingError("Input text cannot be empty.")

        chunks = []
        step = self.chunk_size - self.chunk_overlap
        start = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))

            chunks.append(
                TextChunk(
                    chunk_id=len(chunks),
                    text=text[start:end],
                    start_offset=start,
                    end_offset=end
                )
            )

            if end >= len(text):
                break

            start += step

        return chunks

    def chunk_pages(self, page_records, document_id):
        """Create overlapping chunks while preserving page numbers."""

        if not isinstance(page_records, list) or not page_records:
            raise TextChunkingError("Page records cannot be empty.")

        combined_text = []
        page_ranges = []
        current_offset = 0

        for record in page_records:
            if not isinstance(record, dict):
                raise TextChunkingError("Invalid page record.")

            page_number = record.get("page_number")
            page_text = record.get("text", "")

            if not isinstance(page_number, int):
                raise TextChunkingError("Invalid page number.")

            if not isinstance(page_text, str):
                raise TextChunkingError("Invalid page text.")

            if not page_text:
                continue

            if combined_text:
                separator = "\n\n"
                combined_text.append(separator)
                current_offset += len(separator)

            start = current_offset
            combined_text.append(page_text)
            current_offset += len(page_text)
            end = current_offset

            page_ranges.append({
                "page_number": page_number,
                "start": start,
                "end": end
            })

        full_text = "".join(combined_text)

        if not full_text.strip():
            raise TextChunkingError("No page text available.")

        chunks = self.chunk_text(full_text)
        page_aware_chunks = []

        for chunk in chunks:
            matched_pages = [
                page["page_number"]
                for page in page_ranges
                if chunk.start_offset < page["end"]
                and chunk.end_offset > page["start"]
            ]

            page_aware_chunks.append(
                TextChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    start_offset=chunk.start_offset,
                    end_offset=chunk.end_offset,
                    document_id=document_id,
                    page_numbers=matched_pages
                )
            )

        LOGGER.info(
            "Created %d page-aware chunks for %s.",
            len(page_aware_chunks),
            document_id
        )

        return page_aware_chunks

    def save_chunks(self, document_name, chunks):
        """Save chunks in JSON format."""

        self.chunks_dir.mkdir(parents=True, exist_ok=True)

        output_path = self.chunks_dir / f"{document_name}.json"

        payload = {
            "document_name": document_name,
            "document_id": document_name,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "chunk_count": len(chunks),
            "chunks": [asdict(chunk) for chunk in chunks]
        }

        try:
            output_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )
        except (OSError, TypeError, ValueError) as exc:
            raise ChunkSaveError(
                f"Could not save chunks: {exc}"
            ) from exc

        LOGGER.info("Saved chunks to %s", output_path)
        return output_path

    def process_page_json(self, page_json_path):
        """Read page JSON, create chunks and save them."""

        page_json_path = Path(page_json_path)

        if not page_json_path.exists():
            raise ChunkSaveError(
                f"Page JSON not found: {page_json_path}"
            )

        try:
            payload = json.loads(
                page_json_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise ChunkSaveError(
                f"Could not read page JSON: {exc}"
            ) from exc

        document_id = payload.get(
            "document_name", page_json_path.stem
        )

        page_records = payload.get("pages", [])

        chunks = self.chunk_pages(page_records, document_id)

        return self.save_chunks(document_id, chunks)


def main():
    import sys

    if len(sys.argv) != 2:
        print(
            "Usage: python text_chunker.py "
            "<page_level_json_file>"
        )
        return 1

    chunker = TextChunker()

    try:
        output = chunker.process_page_json(Path(sys.argv[1]))
        print(f"Chunking successful. Saved to: {output}")
    except (TextChunkingError, ChunkSaveError) as exc:
        LOGGER.error("Chunking failed: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

