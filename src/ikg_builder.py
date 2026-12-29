
"""Build an Informed Knowledge Graph (IKG)."""

import json
import logging
import re
from pathlib import Path

import networkx as nx

LOGGER = logging.getLogger("document_graphrag.ikg_builder")


class IKGBuilder:

    def __init__(
        self,
        keywords_dir=Path("data/keywords"),
        chunks_dir=Path("data/chunks"),
        graph_dir=Path("data/graph"),
    ):
        self.keywords_dir = Path(keywords_dir)
        self.chunks_dir = Path(chunks_dir)
        self.graph_dir = Path(graph_dir)

    @staticmethod
    def normalize_keyword(keyword):
        return re.sub(r"\s+", " ", keyword.strip().lower())

    def load_data(self):
        """Load extracted keywords and corresponding chunk metadata."""

        if not self.keywords_dir.exists():
            raise FileNotFoundError("Keywords directory not found.")

        keyword_files = list(self.keywords_dir.glob("*.json"))

        if not keyword_files:
            raise FileNotFoundError("No keyword JSON files found.")

        documents = {}

        for keyword_file in keyword_files:
            keyword_data = json.loads(
                keyword_file.read_text(encoding="utf-8")
            )

            document_id = keyword_data["document_name"]

            chunk_file = self.chunks_dir / f"{document_id}.json"

            if not chunk_file.exists():
                raise FileNotFoundError(
                    f"Chunk file not found: {chunk_file}"
                )

            chunk_data = json.loads(
                chunk_file.read_text(encoding="utf-8")
            )

            chunk_metadata = {
                chunk["chunk_id"]: chunk
                for chunk in chunk_data["chunks"]
            }

            documents[document_id] = {
                "keyword_chunks": keyword_data["chunks"],
                "chunk_metadata": chunk_metadata,
            }

        return documents

    def build_graph(self, documents):
        """Create chunk-to-keyword relationships."""

        graph = nx.DiGraph()

        for document_id, data in documents.items():

            for entry in data["keyword_chunks"]:

                chunk_id = entry["chunk_id"]

                chunk = data["chunk_metadata"].get(chunk_id)

                if chunk is None:
                    LOGGER.warning(
                        "Chunk %s missing in %s",
                        chunk_id,
                        document_id
                    )
                    continue

                chunk_node = f"chunk::{document_id}::{chunk_id}"

                graph.add_node(
                    chunk_node,
                    node_type="chunk",
                    document_id=document_id,
                    chunk_id=int(chunk_id),
                    page_numbers=",".join(
                        str(page)
                        for page in chunk.get("page_numbers", [])
                    ),
                )

                for keyword_entry in entry.get("keywords", []):

                    keyword_text = keyword_entry["text"].strip()
                    normalized = self.normalize_keyword(keyword_text)

                    if not normalized:
                        continue

                    keyword_node = f"keyword::{normalized}"

                    if not graph.has_node(keyword_node):
                        graph.add_node(
                            keyword_node,
                            node_type="keyword",
                            keyword=normalized,
                        )

                    graph.add_edge(
                        chunk_node,
                        keyword_node,
                        relation="contains_keyword",
                        score=float(keyword_entry["score"]),
                    )

        return graph

    def save_graph(self, graph):
        """Save IKG as GraphML and JSON."""

        self.graph_dir.mkdir(parents=True, exist_ok=True)

        graphml_path = self.graph_dir / "informed_knowledge_graph.graphml"
        json_path = self.graph_dir / "informed_knowledge_graph.json"

        nx.write_graphml(graph, graphml_path)

        payload = {
            "node_count": graph.number_of_nodes(),
            "edge_count": graph.number_of_edges(),
            "nodes": [
                {"id": node, **attributes}
                for node, attributes in graph.nodes(data=True)
            ],
            "edges": [
                {
                    "source": source,
                    "target": target,
                    **attributes,
                }
                for source, target, attributes in graph.edges(data=True)
            ],
        }

        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return graphml_path, json_path

    def build_and_save(self):
        documents = self.load_data()
        graph = self.build_graph(documents)
        paths = self.save_graph(graph)

        LOGGER.info(
            "IKG created: %d nodes and %d edges.",
            graph.number_of_nodes(),
            graph.number_of_edges(),
        )

        return graph, paths


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    builder = IKGBuilder()
    graph, paths = builder.build_and_save()

    print("IKG created successfully!")
    print("Nodes:", graph.number_of_nodes())
    print("Edges:", graph.number_of_edges())
    print("GraphML:", paths[0])
    print("JSON:", paths[1])
