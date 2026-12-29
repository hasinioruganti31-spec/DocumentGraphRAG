
"""Chat service for multi-document Document GraphRAG."""

from typing import Any

from src.database import DocumentDatabase
from src.graphrag_retriever import GraphRAGRetriever
from src.reranker import BGEReranker
from src.llm_generator import (
    LLMGenerator,
    ContextChunk,
    LLMGeneratorError,
)


class ChatService:
    """Coordinates retrieval and answer generation for selected PDFs."""

    def __init__(self):
        self.database = DocumentDatabase()
        self.llm_generator = LLMGenerator()

        # Load the comparatively heavy reranker only when needed.
        self._reranker = None

    def _get_reranker(self):
        if self._reranker is None:
            self._reranker = BGEReranker()

        return self._reranker

    def answer_question(
        self,
        question: str,
        document_ids: list[str],
        top_k: int = 5,
    ) -> dict[str, Any]:

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty.")

        if not document_ids:
            raise ValueError("Select at least one document.")

        if top_k < 1 or top_k > 20:
            raise ValueError("top_k must be between 1 and 20.")

        # Remove duplicate document IDs while preserving order.
        document_ids = list(dict.fromkeys(document_ids))

        reranker = self._get_reranker()
        all_chunks = []
        selected_documents = []

        # Retrieve only from the documents selected by the user.
        for document_id in document_ids:

            document = self.database.get_document(document_id)

            if not document:
                raise ValueError(
                    f"Document not found: {document_id}"
                )

            if document["status"] != "ready":
                raise ValueError(
                    f"Document '{document['original_filename']}' "
                    f"is not ready. Current status: {document['status']}"
                )

            retriever = GraphRAGRetriever(
                document_id=document_id,
                reranker=reranker,
            )

            retrieved_chunks = retriever.retrieve(
                question,
                top_k=top_k,
                initial_k=10,
                candidate_k=20,
            )

            selected_documents.append({
                "document_id": document_id,
                "filename": document["original_filename"],
            })

            for chunk in retrieved_chunks:
                all_chunks.append({
                    **chunk,
                    "document_name": document["original_filename"],
                })

        if not all_chunks:
            raise ValueError(
                "No relevant content was retrieved from the selected PDFs."
            )

        # Combine results from all selected documents.
        all_chunks.sort(
            key=lambda item: item.get("reranker_score", 0.0),
            reverse=True,
        )

        final_chunks = all_chunks[:top_k]

        # Convert retrieved chunks into the format expected by Gemini.
        context_chunks = []

        for chunk in final_chunks:
            context_chunks.append(
                ContextChunk(
                    chunk_id=str(chunk.get("chunk_id", "unknown")),
                    text=chunk["text"],
                    source=chunk.get("document_name", "unknown"),
                    score=chunk.get("reranker_score"),
                    metadata={
                        "document_id": chunk.get("document_id"),
                        "document_name": chunk.get("document_name"),
                        "page_numbers": chunk.get("page_numbers", []),
                        "retrieval_sources": chunk.get(
                            "retrieval_sources", []
                        ),
                    },
                )
            )

        # Generate an answer using only the retrieved PDF context.
        result = self.llm_generator.generate_answer(
            question=question,
            chunks=context_chunks,
        )

        return {
            "question": question,
            "answer": result.answer,
            "model_name": result.model_name,
            "selected_documents": selected_documents,
            "sources": result.sources,
        }
