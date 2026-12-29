
import json
import logging
import re
from pathlib import Path
from collections import defaultdict

import yake

logger = logging.getLogger("document_graphrag.uks_retriever")
logging.basicConfig(level=logging.INFO)


class UKSRetriever:
    """
    Uninformed Keyword Search (UKS).

    Extracts keywords from a user query using YAKE
    and retrieves connected chunks through the IKG.
    Supports document-specific graph and chunk directories.
    """

    def __init__(self, ikg_path=None, chunks_dir=None):
        self.project_root = Path(__file__).resolve().parent.parent

        self.ikg_path = (
            Path(ikg_path)
            if ikg_path is not None
            else self.project_root
            / "data"
            / "graph"
            / "informed_knowledge_graph.json"
        )

        self.chunk_dir = (
            Path(chunks_dir)
            if chunks_dir is not None
            else self.project_root / "data" / "chunks"
        )

        self.keyword_to_chunks = defaultdict(list)
        self.chunk_lookup = {}
        self.known_keywords = set()

        logger.info("Initializing YAKE keyword extractor...")

        self.keyword_model = yake.KeywordExtractor(
            lan="en",
            n=2,
            dedupLim=0.8,
            top=10
        )

        self._load_ikg()
        self._load_chunks()

    def _load_ikg(self):
        if not self.ikg_path.exists():
            raise FileNotFoundError(
                f"IKG file not found: {self.ikg_path}"
            )

        with open(self.ikg_path, "r", encoding="utf-8") as file:
            graph_data = json.load(file)

        for edge in graph_data.get("edges", []):
            source = edge.get("source", "")
            target = edge.get("target", "")

            if (
                source.startswith("chunk::")
                and target.startswith("keyword::")
            ):
                keyword = target.replace("keyword::", "", 1)

                self.keyword_to_chunks[keyword].append(source)
                self.known_keywords.add(keyword)

        logger.info(
            "Loaded %d keywords from IKG",
            len(self.known_keywords)
        )

    def _load_chunks(self):
        if not self.chunk_dir.exists():
            raise FileNotFoundError(
                f"Chunk directory not found: {self.chunk_dir}"
            )

        for file_path in self.chunk_dir.glob("*.json"):
            with open(file_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            document_id = data.get("document_id", file_path.stem)

            for chunk in data.get("chunks", []):
                chunk_id = chunk.get("chunk_id")

                if chunk_id is None:
                    continue

                key = (document_id, int(chunk_id))

                self.chunk_lookup[key] = {
                    "document_id": document_id,
                    "chunk_id": int(chunk_id),
                    "text": chunk.get("text", ""),
                    "page_numbers": chunk.get("page_numbers", [])
                }

        logger.info("Loaded %d chunks", len(self.chunk_lookup))

    @staticmethod
    def _normalize(text):
        return re.sub(r"\s+", " ", text.lower()).strip()

    def extract_query_keywords(self, query, top_n=5):
        extracted = self.keyword_model.extract_keywords(query)

        return [
            self._normalize(keyword)
            for keyword, score in extracted[:top_n]
        ]

    def retrieve(self, query, top_k=5):
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        query_keywords = self.extract_query_keywords(query)

        matched_keywords = [
            keyword
            for keyword in query_keywords
            if keyword in self.known_keywords
        ]

        candidate_scores = defaultdict(float)
        candidate_keywords = defaultdict(set)

        for keyword in matched_keywords:
            for node_id in self.keyword_to_chunks.get(keyword, []):
                parts = node_id.split("::", 2)

                if len(parts) != 3:
                    continue

                document_id = parts[1]
                chunk_id = int(parts[2])
                key = (document_id, chunk_id)

                if key not in self.chunk_lookup:
                    continue

                candidate_scores[key] += 1
                candidate_keywords[key].add(keyword)

        results = []

        for key, score in candidate_scores.items():
            results.append({
                **self.chunk_lookup[key],
                "score": score,
                "matched_keywords": sorted(candidate_keywords[key])
            })

        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return {
            "query": query,
            "query_keywords": query_keywords,
            "matched_keywords": matched_keywords,
            "results": results[:top_k]
        }


if __name__ == "__main__":
    retriever = UKSRetriever()

    test_query = (
        "How does knowledge graph improve "
        "retrieval augmented generation?"
    )

    output = retriever.retrieve(test_query, top_k=5)

    print("\nUKS TEST RESULTS")
    print("Query:", output["query"])
    print("Extracted keywords:", output["query_keywords"])
    print("Matched IKG keywords:", output["matched_keywords"])
    print("Retrieved chunks:", len(output["results"]))

    for result in output["results"]:
        print(
            f"\nChunk: {result['chunk_id']} "
            f"| Pages: {result['page_numbers']} "
            f"| Score: {result['score']}"
        )
        print("Matched:", result["matched_keywords"])
        print(result["text"][:250])

