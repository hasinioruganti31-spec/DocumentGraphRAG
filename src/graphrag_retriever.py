
import json
import logging
import re
from pathlib import Path

from src.retriever import Retriever
from src.ics_retriever import ICSRetriever
from src.iks_retriever import IKSRetriever
from src.uks_retriever import UKSRetriever
from src.reranker import BGEReranker


logger = logging.getLogger("document_graphrag")
logging.basicConfig(level=logging.INFO)


class GraphRAGRetriever:
    """
    Document-specific GraphRAG retrieval pipeline.

    1. FAISS semantic retrieval
    2. ICS chapter/section retrieval
    3. IKS informed keyword retrieval
    4. UKS query keyword retrieval
    5. Candidate merging and deduplication
    6. Optional bibliography filtering
    7. BGE cross-encoder reranking

    Expected directory structure:

    data/artifacts/<document_id>/
        chunks/
        embeddings/
        faiss/
        graphs/
            document_knowledge_graph.json
            informed_knowledge_graph.json
    """

    def __init__(
        self,
        document_id,
        artifacts_root=None,
        reranker=None,
        filter_reference_chunks=False
    ):
        if not document_id:
            raise ValueError("document_id is required.")

        self.project_root = Path(__file__).resolve().parent.parent
        self.document_id = str(document_id)

        if artifacts_root is None:
            artifacts_root = self.project_root / "data" / "artifacts"

        self.document_dir = Path(artifacts_root) / self.document_id

        self.chunks_dir = self.document_dir / "chunks"
        self.embeddings_dir = self.document_dir / "embeddings"
        self.faiss_dir = self.document_dir / "faiss"
        self.graphs_dir = self.document_dir / "graphs"

        self.dkg_path = (
            self.graphs_dir / "document_knowledge_graph.json"
        )

        self.ikg_path = (
            self.graphs_dir / "informed_knowledge_graph.json"
        )

        self.filter_reference_chunks = filter_reference_chunks

        logger.info(
            "Initializing GraphRAG for document: %s",
            self.document_id
        )

        self._validate_artifacts()

        # 1. FAISS semantic retriever
        self.faiss = Retriever(
            faiss_dir=self.faiss_dir,
            embeddings_dir=self.embeddings_dir,
            chunks_dir=self.chunks_dir
        )

        # 2. Intra-chapter/section retrieval
        self.ics = ICSRetriever(
            graph_path=self.dkg_path,
            chunks_dir=self.chunks_dir
        )

        # 3. Informed keyword retrieval
        self.iks = IKSRetriever(
            ikg_path=self.ikg_path,
            chunks_dir=self.chunks_dir
        )

        # 4. Uninformed keyword retrieval
        self.uks = UKSRetriever(
            ikg_path=self.ikg_path,
            chunks_dir=self.chunks_dir
        )

        # Reuse a shared reranker when one is supplied.
        self.reranker = reranker if reranker is not None else BGEReranker()

        self.chunk_metadata = self._load_chunk_metadata()

        logger.info(
            "GraphRAG initialized successfully for %s.",
            self.document_id
        )

    # --------------------------------------------------
    # VALIDATE DOCUMENT ARTIFACTS
    # --------------------------------------------------

    def _validate_artifacts(self):
        required_paths = [
            self.chunks_dir,
            self.embeddings_dir,
            self.faiss_dir,
            self.dkg_path,
            self.ikg_path
        ]

        missing = [
            str(path)
            for path in required_paths
            if not path.exists()
        ]

        if missing:
            raise FileNotFoundError(
                "Required GraphRAG artifacts are missing:\n"
                + "\n".join(missing)
            )

    # --------------------------------------------------
    # LOAD CHUNK METADATA
    # --------------------------------------------------

    def _load_chunk_metadata(self):
        metadata = {}

        for file_path in self.chunks_dir.glob("*.json"):
            try:
                with open(file_path, "r", encoding="utf-8") as file:
                    data = json.load(file)

                document_id = str(
                    data.get("document_id", file_path.stem)
                )

                if document_id != self.document_id:
                    continue

                for chunk in data.get("chunks", []):
                    chunk_id = chunk.get("chunk_id")

                    if chunk_id is None:
                        continue

                    key = (document_id, int(chunk_id))

                    metadata[key] = {
                        "page_numbers": chunk.get("page_numbers", []),
                        "text": chunk.get("text", "")
                    }

            except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
                logger.warning(
                    "Could not load chunk metadata from %s: %s",
                    file_path,
                    error
                )

        logger.info(
            "Loaded metadata for %d chunks.",
            len(metadata)
        )

        return metadata

    # --------------------------------------------------
    # REFERENCE DETECTION
    # --------------------------------------------------

    @staticmethod
    def _is_reference_chunk(text):
        if not isinstance(text, str) or not text.strip():
            return False

        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        if not lines:
            return False

        if any(
            re.match(
                r"^(references|bibliography|reference list)\s*$",
                line,
                re.IGNORECASE
            )
            for line in lines
        ):
            return True

        numbered_entries = 0

        for index, line in enumerate(lines):
            if re.match(r"^\d{1,3}\.\s+\S+", line):
                numbered_entries += 1

            elif re.match(r"^\d{1,3}\.\s*$", line):
                if index + 1 < len(lines):
                    next_line = lines[index + 1]

                    if re.match(r"^[A-Z][A-Za-z'-]+,\s*", next_line):
                        numbered_entries += 1

        bibliography_patterns = [
            r"\[CrossRef\]",
            r"\barXiv\b",
            r"\bIn Proceedings\b",
            r"\bdoi\s*:",
            r"https?://doi\.org/",
            r"\bpp\.\s*\d+",
            r"\bSpringer\b",
            r"\bIEEE\b",
            r"\bACM\b",
            r"\bJ\.\s+[A-Z]"
        ]

        signal_count = sum(
            1
            for pattern in bibliography_patterns
            if re.search(pattern, text, re.IGNORECASE)
        )

        if numbered_entries >= 2 and signal_count >= 1:
            return True

        if len(lines) >= 3:
            numbered_ratio = numbered_entries / len(lines)

            if numbered_entries >= 3 and numbered_ratio >= 0.30:
                return True

        return False

    # --------------------------------------------------
    # GET UNIQUE CHUNK KEY
    # --------------------------------------------------

    @staticmethod
    def _get_chunk_key(candidate):
        document_id = candidate.get("document_id")

        if document_id is None:
            document_id = candidate.get("document_name", "unknown")

        chunk_id = candidate.get("chunk_id")

        if chunk_id is None:
            raise ValueError("Missing chunk_id.")

        return str(document_id), int(chunk_id)

    # --------------------------------------------------
    # MERGE CANDIDATES
    # --------------------------------------------------

    def _merge_candidate(self, candidates, candidate, source):
        if not isinstance(candidate, dict):
            return

        text = candidate.get("text")

        if not isinstance(text, str) or not text.strip():
            return

        try:
            document_id, chunk_id = self._get_chunk_key(candidate)
        except (TypeError, ValueError):
            logger.warning("Skipping candidate with invalid ID.")
            return

        # Strictly prevent chunks from other documents entering
        # this document's retrieval results.
        if document_id != self.document_id:
            return

        if (
            self.filter_reference_chunks
            and self._is_reference_chunk(text)
        ):
            logger.info("Skipping reference chunk: %s", chunk_id)
            return

        key = (document_id, chunk_id)

        stored_metadata = self.chunk_metadata.get(key, {})

        page_numbers = (
            candidate.get("page_numbers")
            or stored_metadata.get("page_numbers", [])
        )

        if key not in candidates:
            candidates[key] = {
                "document_id": document_id,
                "document_name": candidate.get(
                    "document_name",
                    self.document_id
                ),
                "chunk_id": chunk_id,
                "text": text.strip(),
                "page_numbers": list(page_numbers),
                "retrieval_sources": []
            }

        existing = candidates[key]

        if source not in existing["retrieval_sources"]:
            existing["retrieval_sources"].append(source)

        existing_pages = set(existing.get("page_numbers", []))
        new_pages = set(page_numbers)

        existing["page_numbers"] = sorted(
            existing_pages | new_pages
        )

    # --------------------------------------------------
    # MAIN RETRIEVAL PIPELINE
    # --------------------------------------------------

    def retrieve(
        self,
        query,
        top_k=5,
        initial_k=10,
        candidate_k=20
    ):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if top_k <= 0 or initial_k <= 0 or candidate_k <= 0:
            raise ValueError("All retrieval limits must be positive.")

        logger.info(
            "Starting GraphRAG retrieval for document %s.",
            self.document_id
        )
        logger.info("Query: %s", query)

        candidates = {}

        # STEP 1: FAISS
        logger.info("Running FAISS retrieval...")

        vector_results = self.faiss.retrieve(
            query,
            top_k=initial_k
        )

        seeds = []

        for result in vector_results:
            seed = {
                "document_id": self.document_id,
                "document_name": self.document_id,
                "chunk_id": result.chunk_id,
                "text": result.text
            }

            seeds.append(seed)

            self._merge_candidate(
                candidates,
                seed,
                "FAISS"
            )

        logger.info("FAISS retrieved %d chunks.", len(vector_results))

        # STEP 2: ICS
        if seeds:
            logger.info("Running ICS retrieval...")

            ics_results = self.ics.retrieve(
                seeds,
                top_k=candidate_k
            )

            for result in ics_results:
                self._merge_candidate(
                    candidates,
                    result,
                    "ICS"
                )

            logger.info("ICS retrieved %d chunks.", len(ics_results))

        # STEP 3: IKS
        if seeds:
            logger.info("Running IKS retrieval...")

            iks_results = self.iks.retrieve(
                seeds,
                top_k=candidate_k
            )

            for result in iks_results:
                self._merge_candidate(
                    candidates,
                    result,
                    "IKS"
                )

            logger.info("IKS retrieved %d chunks.", len(iks_results))

        # STEP 4: UKS
        logger.info("Running UKS retrieval...")

        uks_output = self.uks.retrieve(
            query,
            top_k=candidate_k
        )

        uks_results = uks_output.get("results", [])

        for result in uks_results:
            self._merge_candidate(
                candidates,
                result,
                "UKS"
            )

        logger.info("UKS retrieved %d chunks.", len(uks_results))

        # STEP 5: MERGE AND DEDUPLICATE
        merged_candidates = list(candidates.values())

        logger.info(
            "Unique candidates after merging: %d",
            len(merged_candidates)
        )

        if not merged_candidates:
            logger.warning("No relevant candidates found.")
            return []

        # STEP 6: BGE RERANKING
        logger.info("Running BGE reranking...")

        final_results = self.reranker.rerank(
            query=query,
            candidates=merged_candidates,
            top_k=top_k
        )

        logger.info(
            "GraphRAG completed. Final results: %d",
            len(final_results)
        )

        return final_results


# ------------------------------------------------------
# TESTING
# ------------------------------------------------------

if __name__ == "__main__":
    print(
        "GraphRAGRetriever now requires a document_id.\n"
        "Use it after a PDF has been fully processed and indexed."
    )
