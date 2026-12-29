
import logging
from pathlib import Path

from src.database import DocumentDatabase
from src.text_extractor import PDFTextExtractor
from src.text_chunker import TextChunker
from src.embedding_generator import EmbeddingGenerator
from src.faiss_index_builder import FAISSIndexBuilder
from src.keyword_extractor import KeywordExtractor
from src.dkg_builder import DKGBuilder
from src.ikg_builder import IKGBuilder


logger = logging.getLogger("document_graphrag.ingestion")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS_ROOT = PROJECT_ROOT / "data" / "artifacts"


class IngestionService:
    """Processes an uploaded PDF into document-specific GraphRAG artifacts."""

    def __init__(self):
        self.database = DocumentDatabase()

    def process_document(self, document_id: str) -> dict:
        """Run the complete ingestion pipeline for one uploaded PDF."""

        document = self.database.get_document(document_id)

        if not document:
            return {
                "document_id": document_id,
                "status": "failed",
                "error": "Document not found in the database.",
            }

        artifact_dir = ARTIFACTS_ROOT / document_id

        pages_dir = artifact_dir / "pages"
        processed_dir = artifact_dir / "processed"
        chunks_dir = artifact_dir / "chunks"
        embeddings_dir = artifact_dir / "embeddings"
        faiss_dir = artifact_dir / "faiss"
        keywords_dir = artifact_dir / "keywords"
        graphs_dir = artifact_dir / "graphs"

        try:
            self.database.update_status(document_id, "processing")

            pdf_path = Path(document["stored_path"])

            if not pdf_path.exists():
                raise FileNotFoundError(
                    f"Uploaded PDF does not exist: {pdf_path}"
                )

            # Create separate artifact directories for this document.
            for directory in (
                pages_dir,
                processed_dir,
                chunks_dir,
                embeddings_dir,
                faiss_dir,
                keywords_dir,
                graphs_dir,
            ):
                directory.mkdir(parents=True, exist_ok=True)

            # -------------------------------------------------
            # 1. Extract PDF text page by page.
            # -------------------------------------------------
            logger.info("[%s] Extracting PDF pages.", document_id)

            extractor = PDFTextExtractor(
                processed_dir=processed_dir,
                page_data_dir=pages_dir,
            )

            page_records = extractor.extract_pages(pdf_path)

            if not page_records:
                raise ValueError("No pages could be extracted from the PDF.")

            pages_with_text = [
                page for page in page_records
                if page.get("text", "").strip()
            ]

            if not pages_with_text:
                raise ValueError(
                    "The PDF contains no extractable text. "
                    "It may be a scanned PDF requiring OCR."
                )

            # -------------------------------------------------
            # 2. Split extracted text into chunks.
            # -------------------------------------------------
            logger.info("[%s] Creating text chunks.", document_id)

            chunker = TextChunker(chunks_dir=chunks_dir)

            chunks = chunker.chunk_pages(
                page_records=page_records,
                document_id=document_id,
            )

            if not chunks:
                raise ValueError("No text chunks were generated.")

            chunk_file = chunker.save_chunks(
                document_name=document_id,
                chunks=chunks,
            )

            if not chunk_file:
                chunk_file = chunks_dir / f"{document_id}.json"

            # -------------------------------------------------
            # 3. Generate embeddings.
            # -------------------------------------------------
            logger.info("[%s] Generating embeddings.", document_id)

            embedding_generator = EmbeddingGenerator(
                chunks_dir=chunks_dir,
                embeddings_dir=embeddings_dir,
                model_name="all-MiniLM-L6-v2",
            )

            embedding_generator.process_chunk_file(
                Path(chunk_file)
            )

            # -------------------------------------------------
            # 4. Build a document-specific FAISS index.
            # -------------------------------------------------
            logger.info("[%s] Building FAISS index.", document_id)

            faiss_builder = FAISSIndexBuilder(
                embeddings_dir=embeddings_dir,
                faiss_dir=faiss_dir,
            )

            faiss_builder.build_and_save()

            # -------------------------------------------------
            # 5. Extract YAKE keywords.
            # -------------------------------------------------
            logger.info("[%s] Extracting keywords.", document_id)

            keyword_extractor = KeywordExtractor(
                chunks_dir=chunks_dir,
                keywords_dir=keywords_dir,
            )

            keyword_extractor.process_all_chunks()

            # -------------------------------------------------
            # 6. Build Document Knowledge Graph (DKG).
            # -------------------------------------------------
            logger.info("[%s] Building DKG.", document_id)

            dkg_builder = DKGBuilder(
                chunks_dir=chunks_dir,
                graph_dir=graphs_dir,
            )

            dkg_builder.build_and_save()

            # -------------------------------------------------
            # 7. Build Informed Knowledge Graph (IKG).
            # -------------------------------------------------
            logger.info("[%s] Building IKG.", document_id)

            ikg_builder = IKGBuilder(
                keywords_dir=keywords_dir,
                chunks_dir=chunks_dir,
                graph_dir=graphs_dir,
            )

            ikg_builder.build_and_save()

            # -------------------------------------------------
            # 8. Mark document ready only after all stages pass.
            # -------------------------------------------------
            self.database.update_status(
                document_id=document_id,
                status="ready",
                total_pages=len(page_records),
                total_chunks=len(chunks),
                error_message=None,
            )

            logger.info(
                "[%s] Ingestion completed: %d pages, %d chunks.",
                document_id,
                len(page_records),
                len(chunks),
            )

            return {
                "document_id": document_id,
                "status": "ready",
                "total_pages": len(page_records),
                "total_chunks": len(chunks),
                "artifact_directory": str(artifact_dir),
            }

        except Exception as exc:
            logger.exception(
                "[%s] Document ingestion failed.", document_id
            )

            self.database.update_status(
                document_id=document_id,
                status="failed",
                error_message=str(exc)[:2000],
            )

            return {
                "document_id": document_id,
                "status": "failed",
                "error": str(exc),
            }
