from sentence_transformers import SentenceTransformer
import numpy as np

from src import config


class Embedder:
    def __init__(self, model_name: str = config.EMBEDDING_MODEL_NAME, device: str | None = None):
        # device=None lets sentence-transformers auto-detect (cuda if
        # available -- e.g. your local NVIDIA GPU -- else cpu, which is what the
        # deployed Streamlit app will use since it has no GPU).
        self.model = SentenceTransformer(model_name, device=device)
        self.model_name = model_name

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """
        Embed a batch of chunk texts for INDEXING (no instruction prefix --
        bge's asymmetric convention only prefixes queries, not documents).
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 50,
        )
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single user query for SEARCH. Note the instruction prefix
        -- this is what bge-base was trained to expect on the query side.
        """
        prefixed = config.BGE_QUERY_INSTRUCTION + query
        embedding = self.model.encode(prefixed, normalize_embeddings=True)
        return embedding

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        """Batch version of embed_query, used by multi-query retrieval."""
        prefixed = [config.BGE_QUERY_INSTRUCTION + q for q in queries]
        return self.model.encode(prefixed, normalize_embeddings=True, show_progress_bar=False)

