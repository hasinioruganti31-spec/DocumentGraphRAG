
"""Build a hierarchical Document Knowledge Graph (DKG)."""

import json
import logging
import re
from pathlib import Path

import networkx as nx

LOGGER = logging.getLogger("document_graphrag.dkg_builder")


class DKGBuilder:

    def __init__(
        self,
        chunks_dir=Path("data/chunks"),
        graph_dir=Path("data/graph")
    ):
        self.chunks_dir = Path(chunks_dir)
        self.graph_dir = Path(graph_dir)

    def load_chunks(self):
        if not self.chunks_dir.exists():
            raise FileNotFoundError(
                f"Chunks directory not found: {self.chunks_dir}"
            )

        documents = {}

        for file_path in self.chunks_dir.glob("*.json"):
            with open(file_path, "r", encoding="utf-8") as file:
                payload = json.load(file)

            document_id = payload.get(
                "document_id",
                payload.get("document_name", file_path.stem)
            )

            documents[document_id] = payload.get("chunks", [])

        if not documents:
            raise ValueError("No chunk JSON files found.")

        return documents

    @staticmethod
    def extract_section_headings(text):
        """Return all valid numbered headings in a chunk."""

        pattern = re.compile(
            r"^\s*(\d{1,2}(?:\.\d{1,2})*)\.\s+"
            r"([A-Z][A-Za-z0-9][^\n]{2,100})\s*$"
        )

        headings = []

        for line in text.splitlines():
            line = line.strip()
            match = pattern.match(line)

            if not match:
                continue

            number = match.group(1)
            title = match.group(2).strip()

            # Reject date-like headings.
            if re.match(
                r"^\d{1,2}\s+"
                r"(January|February|March|April|May|June|July|"
                r"August|September|October|November|December)\b",
                title,
                re.IGNORECASE
            ):
                continue

            headings.append((number, title))

        return headings

    def build_graph(self, documents):

        graph = nx.DiGraph()

        for document_id, chunks in documents.items():

            document_node = f"document::{document_id}"

            graph.add_node(
                document_node,
                node_type="document",
                title=document_id
            )

            current_section_node = None

            for chunk in chunks:

                chunk_id = int(chunk["chunk_id"])
                chunk_text = chunk["text"]

                # Detect every heading, not just the first.
                headings = self.extract_section_headings(chunk_text)

                for heading_number, heading_title in headings:

                    section_node = (
                        f"section::{document_id}::{heading_number}"
                    )

                    if not graph.has_node(section_node):

                        graph.add_node(
                            section_node,
                            node_type="section",
                            section_number=heading_number,
                            title=heading_title,
                            document_id=document_id
                        )

                        if "." in heading_number:

                            parent_number = heading_number.rsplit(
                                ".", 1
                            )[0]

                            parent_node = (
                                f"section::{document_id}::{parent_number}"
                            )

                            if not graph.has_node(parent_node):

                                graph.add_node(
                                    parent_node,
                                    node_type="section",
                                    section_number=parent_number,
                                    title=f"Section {parent_number}",
                                    document_id=document_id,
                                    placeholder=True
                                )

                                graph.add_edge(
                                    document_node,
                                    parent_node,
                                    relation="contains"
                                )

                            graph.add_edge(
                                parent_node,
                                section_node,
                                relation="has_subsection"
                            )

                        else:

                            graph.add_edge(
                                document_node,
                                section_node,
                                relation="contains"
                            )

                    # Keep updating so the last heading in the chunk wins.
                    current_section_node = section_node

                # Content before the first numbered heading.
                if current_section_node is None:

                    current_section_node = (
                        f"section::{document_id}::unclassified"
                    )

                    if not graph.has_node(current_section_node):

                        graph.add_node(
                            current_section_node,
                            node_type="section",
                            section_number="unclassified",
                            title="Unclassified content",
                            document_id=document_id
                        )

                        graph.add_edge(
                            document_node,
                            current_section_node,
                            relation="contains"
                        )

                chunk_node = (
                    f"chunk::{document_id}::{chunk_id}"
                )

                graph.add_node(
                    chunk_node,
                    node_type="chunk",
                    chunk_id=chunk_id,
                    document_id=document_id,
                    page_numbers=",".join(
                        str(page)
                        for page in chunk.get("page_numbers", [])
                    ),
                    text=chunk_text
                )

                graph.add_edge(
                    current_section_node,
                    chunk_node,
                    relation="contains"
                )

        return graph

    def save_graph(self, graph):

        self.graph_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        graphml_path = (
            self.graph_dir / "document_knowledge_graph.graphml"
        )

        json_path = (
            self.graph_dir / "document_knowledge_graph.json"
        )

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
                    **attributes
                }
                for source, target, attributes in graph.edges(data=True)
            ]
        }

        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(
                payload,
                file,
                ensure_ascii=False,
                indent=2
            )

        return graphml_path, json_path

    def build_and_save(self):

        documents = self.load_chunks()
        graph = self.build_graph(documents)
        paths = self.save_graph(graph)

        LOGGER.info(
            "DKG created: %d nodes and %d edges.",
            graph.number_of_nodes(),
            graph.number_of_edges()
        )

        return graph, paths


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    builder = DKGBuilder()
    graph, paths = builder.build_and_save()

    print("\nDKG created successfully!")
    print("Nodes:", graph.number_of_nodes())
    print("Edges:", graph.number_of_edges())
    print("GraphML:", paths[0])
    print("JSON:", paths[1])
