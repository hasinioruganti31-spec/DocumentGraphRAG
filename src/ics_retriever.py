import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger("document_graphrag.ics_retriever")


class ICSRetriever:
    def __init__(
        self,
        graph_path="data/graph/document_knowledge_graph.json",
        chunks_dir="data/chunks"
    ):
        self.graph_path = Path(graph_path)
        self.chunks_dir = Path(chunks_dir)

        self.section_chunks = {}
        self.chunk_sections = {}
        self.chunk_data = {}

        self.load_graph()
        self.load_chunks()

    def load_graph(self):
        if not self.graph_path.exists():
            raise FileNotFoundError(
                f"DKG not found: {self.graph_path}"
            )

        with open(self.graph_path, "r", encoding="utf-8") as file:
            graph = json.load(file)

        nodes = {
            node["id"]: node
            for node in graph["nodes"]
        }

        for edge in graph["edges"]:
            source = edge["source"]
            target = edge["target"]

            source_node = nodes.get(source, {})
            target_node = nodes.get(target, {})

            if (
                source_node.get("node_type") == "section"
                and target_node.get("node_type") == "chunk"
            ):
                document_id = target_node["document_id"]
                chunk_id = int(target_node["chunk_id"])

                key = (document_id, chunk_id)

                self.section_chunks.setdefault(source, []).append(key)
                self.chunk_sections[key] = source

        LOGGER.info(
            "Loaded DKG section mappings: %d sections",
            len(self.section_chunks)
        )

    def load_chunks(self):
        for file_path in self.chunks_dir.glob("*.json"):
            with open(file_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            document_id = data.get(
                "document_id",
                data.get("document_name", file_path.stem)
            )

            for chunk in data.get("chunks", []):
                key = (document_id, int(chunk["chunk_id"]))
                self.chunk_data[key] = chunk

        LOGGER.info(
            "Loaded %d chunks",
            len(self.chunk_data)
        )

    def retrieve(self, initial_chunks, top_k=5):
        results = []
        seen = set()

        for initial in initial_chunks:
            document_id = initial["document_id"]
            chunk_id = int(initial["chunk_id"])

            seed_key = (document_id, chunk_id)
            section_node = self.chunk_sections.get(seed_key)

            if section_node is None:
                continue

            related_chunks = self.section_chunks.get(
                section_node, []
            )

            for related_key in related_chunks:
                if related_key in seen:
                    continue

                seen.add(related_key)

                chunk = self.chunk_data.get(related_key)

                if chunk is None:
                    continue

                results.append({
                    "document_id": related_key[0],
                    "chunk_id": related_key[1],
                    "section_node": section_node,
                    "text": chunk["text"],
                    "page_numbers": chunk.get("page_numbers", [])
                })

        return results[:top_k]


if __name__ == "__main__":
    retriever = ICSRetriever()

    # Find a section containing multiple chunks for testing.
    test_section = next(
        (
            (section, chunks)
            for section, chunks in retriever.section_chunks.items()
            if len(chunks) > 1
        ),
        None
    )

    if test_section is None:
        print("No section with multiple chunks was found.")
    else:
        section, chunks = test_section
        seed = chunks[0]

        results = retriever.retrieve(
            [{
                "document_id": seed[0],
                "chunk_id": seed[1]
            }],
            top_k=5
        )

        print("\nICS TEST RESULTS")
        print("Section:", section)
        print("Seed chunk:", seed[1])
        print("Retrieved chunks:", len(results))

        for result in results:
            print(
                f"\nChunk {result['chunk_id']} | "
                f"Pages: {result['page_numbers']}"
            )
            print(result["text"][:200])