from sentence_transformers import CrossEncoder

from src import config


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = config.TOP_K_AFTER_RERANK,
    ) -> list[dict]:
        """
        candidates: list of dicts that each have a "text" key (as produced
        by vector_store.hybrid_search). Returns the same dicts, sorted by
        cross-encoder relevance score descending, truncated to top_k, with
        a "rerank_score" field added for transparency/debugging.
        """
        if not candidates:
            return []

        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs)

        for candidate, score in zip(candidates, scores):
            candidate["rerank_score"] = float(score)

        reranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
        return reranked[:top_k]

