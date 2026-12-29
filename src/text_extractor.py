
"""PDF text extraction with page-level metadata for DocumentGraphRAG."""

import json
import logging
from pathlib import Path

import fitz


LOGGER = logging.getLogger("document_graphrag.text_extractor")


class PDFOpenError(Exception):
    pass


class PDFTextExtractionError(Exception):
    pass


class ProcessedTextSaveError(Exception):
    pass


class PDFTextExtractor:
    PAGE_SEPARATOR = "\n\n"
    OUTPUT_ENCODING = "utf-8"

    def __init__(
        self,
        processed_dir=Path("data/processed"),
        page_data_dir=Path("data/processed_pages"),
    ):
        self.processed_dir = Path(processed_dir)
        self.page_data_dir = Path(page_data_dir)

    def extract_pages(self, pdf_path):
        """Extract text separately from every PDF page."""

        pdf_path = Path(pdf_path)

        if not pdf_path.exists() or not pdf_path.is_file():
            raise PDFOpenError(f"PDF not found: {pdf_path}")

        try:
            document = fitz.open(pdf_path)
        except Exception as exc:
            raise PDFOpenError(
                f"Could not open PDF: {exc}"
            ) from exc

        page_records = []

        try:
            if document.is_encrypted and not document.authenticate(""):
                raise PDFOpenError("PDF requires a password.")

            for page_index in range(document.page_count):
                try:
                    page = document.load_page(page_index)
                    page_text = page.get_text("text").strip()
                except Exception as exc:
                    raise PDFTextExtractionError(
                        f"Could not extract page {page_index + 1}: {exc}"
                    ) from exc

                page_records.append({
                    "page_number": page_index + 1,
                    "text": page_text
                })

        finally:
            document.close()

        if not any(record["text"] for record in page_records):
            raise PDFTextExtractionError(
                f"No extractable text found in {pdf_path}"
            )

        self._save_page_data(pdf_path, page_records)

        LOGGER.info(
            "Extracted %d pages from %s",
            len(page_records),
            pdf_path.name
        )

        return page_records

    def extract_text(self, pdf_path):
        """Backward-compatible method returning one combined string."""

        page_records = self.extract_pages(pdf_path)

        extracted_text = self.PAGE_SEPARATOR.join(
            record["text"]
            for record in page_records
            if record["text"]
        ).strip()

        self.processed_dir.mkdir(parents=True, exist_ok=True)

        output_path = self.processed_dir / f"{Path(pdf_path).stem}.txt"

        try:
            output_path.write_text(
                extracted_text,
                encoding=self.OUTPUT_ENCODING
            )
        except OSError as exc:
            raise ProcessedTextSaveError(
                f"Could not save extracted text: {exc}"
            ) from exc

        LOGGER.info("Saved combined text to %s", output_path)

        return extracted_text

    def _save_page_data(self, pdf_path, page_records):
        """Save page-level extraction results as JSON."""

        self.page_data_dir.mkdir(parents=True, exist_ok=True)

        output_path = (
            self.page_data_dir / f"{Path(pdf_path).stem}.json"
        )

        payload = {
            "document_name": Path(pdf_path).stem,
            "total_pages": len(page_records),
            "pages": page_records
        }

        try:
            output_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding=self.OUTPUT_ENCODING
            )
        except OSError as exc:
            raise ProcessedTextSaveError(
                f"Could not save page metadata: {exc}"
            ) from exc

        LOGGER.info("Saved page metadata to %s", output_path)


def main():
    import sys

    if len(sys.argv) != 2:
        print("Usage: python text_extractor.py <path_to_pdf>")
        return 1

    extractor = PDFTextExtractor()

    try:
        text = extractor.extract_text(Path(sys.argv[1]))
        print(f"Extraction successful: {len(text)} characters")
    except (
        PDFOpenError,
        PDFTextExtractionError,
        ProcessedTextSaveError
    ) as exc:
        LOGGER.error("Extraction failed: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

