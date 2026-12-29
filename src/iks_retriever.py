
import json
import logging
from pathlib import Path
from collections import defaultdict

logger = logging.getLogger("document_graphrag.iks_retriever")
logging.basicConfig(level=logging.INFO)


class IKSRetriever:
    """
    Informed Keyword Search (IKS).

    Retrieves chunks connected through keywords shared with
    initially retrieved chunks in the Informed Knowledge Graph.
    Supports document-specific graph and chunk directories.
    """

    def __init__(
        self,
        ikg_path=None,
        chunks_dir=None
    ):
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

        self.chunk_to_keywords = defaultdict(list)
        self.keyword_to_chunks = defaultdict(list)
        self.chunk_lookup = {}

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
            source = edge.get("source")
            target = edge.get("target")

            if not source or not target:
                continue

            if (
                source.startswith("chunk::")
                and target.startswith("keyword::")
            ):
                keyword = target.replace("keyword::", "", 1)

                self.chunk_to_keywords[source].append(keyword)
                self.keyword_to_chunks[keyword].append(source)

        logger.info(
            "Loaded IKG: %d chunk-keyword connections",
            sum(len(v) for v in self.chunk_to_keywords.values())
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

    def retrieve(self, initial_chunks, top_k=5, exclude_seed=True):
        """
        Find chunks sharing IKG keywords with initial chunks.
        """

        seed_nodes = set()
        matched_keywords = set()

        for item in initial_chunks:
            document_id = item.get("document_id")
            chunk_id = int(item.get("chunk_id"))

            node_id = f"chunk::{document_id}::{chunk_id}"
            seed_nodes.add(node_id)

            for keyword in self.chunk_to_keywords.get(node_id, []):
                matched_keywords.add(keyword)

        candidate_scores = defaultdict(float)
        candidate_keywords = defaultdict(set)

        for keyword in matched_keywords:
            for candidate_node in self.keyword_to_chunks.get(keyword, []):
                if exclude_seed and candidate_node in seed_nodes:
                    continue

                parts = candidate_node.split("::")

                if len(parts) < 3:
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
            chunk = self.chunk_lookup[key]

            results.append({
                **chunk,
                "score": score,
                "matched_keywords": sorted(candidate_keywords[key])
            })

        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return results[:top_k]


if __name__ == "__main__":
    retriever = IKSRetriever()

    seed = {
        "document_id": "Document_GraphRAG_Knowledge_Graph_Enhanced_Retriev",
        "chunk_id": 10
    }

    results = retriever.retrieve([seed], top_k=5)

    print("\nIKS TEST RESULTS")
    print("Seed chunk:", seed["chunk_id"])
    print("Retrieved chunks:", len(results))

    for result in results:
        print(
            f"\nChunk: {result['chunk_id']} "
            f"| Pages: {result['page_numbers']} "
            f"| Score: {result['score']}"
        )
        print("Matched keywords:", result["matched_keywords"])
        print(result["text"][:250])
