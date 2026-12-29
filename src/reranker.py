
from sentence_transformers import CrossEncoder


class BGEReranker:
    """
    Reranks retrieved document chunks using
    BAAI/bge-reranker-v2-m3.

    Higher reranker scores indicate greater relevance
    between the query and the document chunk.
    """

    DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"

    def __init__(self, model_name=DEFAULT_MODEL, batch_size=4):
        self.model_name = model_name
        self.batch_size = batch_size

        print(f"Loading reranker model: {model_name}")

        self.model = CrossEncoder(
            model_name,
            max_length=512,
            device="cpu"
        )

        print("BGE Reranker loaded successfully.")

    def rerank(self, query, candidates, top_k=5):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not candidates:
            return []

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        valid_candidates = [
            candidate
            for candidate in candidates
            if isinstance(candidate.get("text"), str)
            and candidate["text"].strip()
        ]

        if not valid_candidates:
            return []

        # Create query-document pairs
        pairs = [
            [query, candidate["text"]]
            for candidate in valid_candidates
        ]

        print(
            f"Reranking {len(pairs)} candidate chunks..."
        )

        # Calculate relevance scores
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False
        )

        # Attach reranker scores
        reranked_results = []

        for candidate, score in zip(valid_candidates, scores):

            result = candidate.copy()

            result["reranker_score"] = float(score)

            reranked_results.append(result)

        # Sort by reranker relevance score
        reranked_results.sort(
            key=lambda item: item["reranker_score"],
            reverse=True
        )

        return reranked_results[:top_k]


if __name__ == "__main__":

    reranker = BGEReranker()

    query = (
        "How does a knowledge graph improve "
        "retrieval augmented generation?"
    )

    sample_candidates = [
        {
            "chunk_id": 1,
            "text": "Knowledge graphs represent entities "
                    "and relationships to improve retrieval."
        },
        {
            "chunk_id": 2,
            "text": "Manufacturing systems use sensors "
                    "to monitor production."
        }
    ]

    results = reranker.rerank(
        query,
        sample_candidates,
        top_k=2
    )

    print("\nRERANKED RESULTS")

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print("Chunk:", result["chunk_id"])
        print(
            "Relevance score:",
            round(result["reranker_score"], 4)
        )
        print("Text:", result["text"])
