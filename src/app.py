
"""Command-line application for the Document GraphRAG system.

Connects GraphRAG retrieval with LLM answer generation.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any

from graphrag_retriever import GraphRAGRetriever
from llm_generator import (
    ContextChunk,
    LLMGenerator,
    LLMGeneratorError,
)

logger = logging.getLogger("document_graphrag.app")

DEFAULT_TOP_K = 5


class AppError(Exception):
    """Raised when the application pipeline fails."""


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Document GraphRAG question-answering system."
    )

    parser.add_argument(
        "question",
        nargs="?",
        default=None,
        help="Question to ask about the document.",
    )

    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of final chunks to retrieve.",
    )

    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable detailed logging.",
    )

    return parser.parse_args(argv)


def prompt_for_question() -> str:
    try:
        question = input("Enter your question: ").strip()
    except (EOFError, KeyboardInterrupt) as exc:
        raise AppError("No question was provided.") from exc

    if not question:
        raise AppError("Question cannot be empty.")

    return question


def normalize_retrieved_chunk(
    raw_chunk: dict[str, Any],
    index: int,
) -> ContextChunk:
    """Convert a GraphRAG result into an LLM context chunk."""

    chunk_id = raw_chunk.get("chunk_id", f"chunk-{index + 1}")

    document_name = (
        raw_chunk.get("document_name")
        or raw_chunk.get("document_id")
        or "unknown document"
    )

    page_numbers = raw_chunk.get("page_numbers", [])

    if page_numbers:
        page_text = ", ".join(str(page) for page in page_numbers)
        source = f"{document_name}, page(s): {page_text}"
    else:
        source = str(document_name)

    # Use the BGE relevance score for source reporting.
    score = raw_chunk.get(
        "reranker_score",
        raw_chunk.get("combined_score", raw_chunk.get("score")),
    )

    metadata = {
        "document_id": raw_chunk.get("document_id"),
        "document_name": document_name,
        "page_numbers": page_numbers,
        "retrieval_sources": raw_chunk.get("retrieval_sources", []),
        "reranker_score": raw_chunk.get("reranker_score"),
    }

    return ContextChunk(
        chunk_id=str(chunk_id),
        text=str(raw_chunk.get("text", "")),
        source=source,
        score=score,
        metadata=metadata,
    )


def retrieve_context(
    retriever: GraphRAGRetriever,
    question: str,
    top_k: int,
) -> list[ContextChunk]:
    """Run the complete GraphRAG retrieval pipeline."""

    logger.info("Starting GraphRAG retrieval.")

    try:
        raw_results = retriever.retrieve(
            query=question,
            top_k=top_k,
            initial_k=10,
            candidate_k=20,
        )
    except Exception as exc:
        logger.exception("GraphRAG retrieval failed.")
        raise AppError(
            f"Failed to retrieve document context: {exc}"
        ) from exc

    if not raw_results:
        raise AppError(
            "No relevant document chunks were retrieved."
        )

    chunks = []

    for index, raw_chunk in enumerate(raw_results):
        chunk = normalize_retrieved_chunk(raw_chunk, index)

        if chunk.text.strip():
            chunks.append(chunk)

    if not chunks:
        raise AppError(
            "Retrieved chunks did not contain usable text."
        )

    logger.info(
        "Prepared %d context chunks for LLM generation.",
        len(chunks),
    )

    return chunks


def print_result(
    question: str,
    chunks: list[ContextChunk],
    answer: str,
    sources: list[dict[str, Any]],
    model_name: str,
) -> None:
    """Display the final answer and its document references."""

    print("\n" + "=" * 75)
    print("DOCUMENT GRAPHRAG - QUESTION ANSWERING")
    print("=" * 75)

    print("\nUSER QUESTION")
    print("-" * 75)
    print(question)

    print("\nRETRIEVED CONTEXT")
    print("-" * 75)
    print(f"Number of chunks: {len(chunks)}")

    for index, chunk in enumerate(chunks, start=1):
        print(f"\n[{index}] Chunk ID: {chunk.chunk_id}")
        print(f"Source: {chunk.source}")
        print(f"Relevance score: {chunk.score}")
        print(
            "Retrieval methods: "
            f"{chunk.metadata.get('retrieval_sources', [])}"
        )

    print("\n" + "=" * 75)
    print("GENERATED ANSWER")
    print("=" * 75)
    print(answer)

    print("\n" + "=" * 75)
    print("SOURCE REFERENCES")
    print("=" * 75)

    if not sources:
        print("(No sources - insufficient context.)")
    else:
        for source in sources:
            print(
                f"[{source['reference']}] "
                f"{source['source']} "
                f"(chunk_id={source['chunk_id']}, "
                f"score={source['score']})"
            )

    print("\n" + "=" * 75)
    print("LLM MODEL")
    print("=" * 75)
    print(model_name)

    print("=" * 75)


def run_pipeline(question: str, top_k: int) -> None:
    """Execute GraphRAG retrieval followed by LLM generation."""

    if top_k <= 0:
        raise AppError("top_k must be greater than zero.")

    logger.info("Initializing GraphRAG retriever...")

    try:
        retriever = GraphRAGRetriever()
    except Exception as exc:
        logger.exception("Could not initialize GraphRAG retriever.")
        raise AppError(
            f"GraphRAG initialization failed: {exc}"
        ) from exc

    chunks = retrieve_context(
        retriever=retriever,
        question=question,
        top_k=top_k,
    )

    logger.info("Initializing LLM generator...")

    generator = LLMGenerator()

    logger.info(
        "Generating answer using model: %s",
        generator.model_name,
    )

    try:
        result = generator.generate_answer(
            question=question,
            chunks=chunks,
        )
    except LLMGeneratorError as exc:
        logger.exception("LLM answer generation failed.")
        raise AppError(
            f"Answer generation failed: {exc}"
        ) from exc

    print_result(
        question=question,
        chunks=chunks,
        answer=result.answer,
        sources=result.sources,
        model_name=result.model_name,
    )


def main() -> int:
    args = parse_arguments()

    configure_logging(verbose=args.verbose)

    try:
        question = (
            args.question
            if args.question
            else prompt_for_question()
        )

        run_pipeline(
            question=question,
            top_k=args.top_k,
        )

    except AppError as exc:
        logger.error("Application error: %s", exc)
        print(f"\nError: {exc}", file=sys.stderr)
        return 1

    except Exception as exc:
        logger.exception("Unexpected application error.")
        print(
            f"\nUnexpected error: {exc}",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
