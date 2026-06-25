""" 
Config all the variables and secret keys 
"""

import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

def _get_secret(key:str, default:str | None = None):
    """ 
    This function gets secret uri, api, key, token from .env file,
    returns str or None
    """
    val = os.environ.get(key, default)
    if val is not None:
        return val
    
    try:
        import streamlit as st 
        return st.secrets.get(key, default)
    except Exception:
        return default


QDRANT_URL = _get_secret("QDRANT_URL")              # e.g. https://xxxx.cloud.qdrant.io
QDRANT_API_KEY = _get_secret("QDRANT_API_KEY")
QDRANT_COLLECTION_NAME = "policy_documents"           # parent chunks (full context, fetched by ID)
QDRANT_CHILD_COLLECTION_NAME = "policy_child_chunks"  # child chunks (dense + sparse, hybrid search)

HF_TOKEN = _get_secret("HUGGING_FACE_TOKEN")

# for local testing
LOCAL_GENERATION_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LOCAL_QUERY_REWRITE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# for deploying in streamlit
HF_INFERENCE_GENERATION_MODEL = "Qwen/Qwen2.5-7B-Instruct"
HF_INFERENCE_QUERY_REWRITE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"
EMBEDDING_DIM = 768  # bge-base output dimension

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# Parent chunks: large, used for giving the LLM full context after retrieval
PARENT_CHUNK_SIZE = 1500
PARENT_CHUNK_OVERLAP = 150

# Child chunks: small, used for precise embedding/retrieval matching
CHILD_CHUNK_SIZE = 350
CHILD_CHUNK_OVERLAP = 50

TOP_K_RETRIEVAL = 10        # how many candidates to pull from vector store per query
TOP_K_AFTER_RERANK = 4      # how many to keep after cross-encoder reranking
HYBRID_ALPHA = 0.5          # 0 = pure BM25 (keyword), 1 = pure vector (semantic), 0.5 = balanced
NUM_MULTI_QUERIES = 3       # number of rewritten query variants to generate

MAX_NEW_TOKENS = 512
GENERATION_TEMPERATURE = 0.1  # low temperature: we want factual, grounded answers, not creativity

SYSTEM_PROMPT = """You are an internal HR & IT policy assistant. Answer ONLY using the provided context excerpts from company documents (IT Security Policy and Employee Handbook).

Rules:
- If the answer is not contained in the context, say "I don't have enough information in the provided documents to answer that."
- Always cite which document and section your answer comes from, using the metadata provided.
- Be concise and precise. Do not invent policy details that are not in the context.
- If multiple context chunks conflict, point out the conflict rather than picking one silently.
"""
