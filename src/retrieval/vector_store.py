import uuid

import numpy as np
from qdrant_client import QdrantClient, models

from src import config
from src.ingestion.chunker import Chunk


# Qdrant point IDs must be unsigned ints or UUID strings -- our chunk_id is
# an arbitrary hex string (from metadata.py's content hash), so we
# deterministically derive a UUID5 from it for the point ID, while still
# storing the original chunk_id string in the payload for filtering/lookup.
# UUID5 (not UUID4) is essential here: it's a pure deterministic function of
# its input, so re-running ingestion on an unchanged PDF produces the SAME
# point IDs, letting Qdrant upsert cleanly instead of creating duplicates.
_UUID_NAMESPACE = uuid.UUID("6f1b1cd4-2e1a-4b8a-9c2a-7e6d4f5a3b2c")


def _chunk_id_to_point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_UUID_NAMESPACE, chunk_id))


def get_client() -> QdrantClient:
    """
    Connect to Qdrant Cloud's free-forever cluster.

    Note on BM25 inference: wherever this client is used (this notebook's
    ingestion AND the deployed Streamlit app), passing `models.Document(...,
    model="Qdrant/bm25")` triggers BM25 sparse-vector computation via the
    `fastembed` library running LOCALLY in this process -- NOT via Qdrant
    Cloud's server-side "Cloud Inference" feature, which requires a paid
    cluster (`cloud_inference=True`). The default here (`cloud_inference`
    left unset, i.e. False) means fastembed computes the BM25 sparse vector
    on whichever machine calls this code, then sends the resulting vector
    over the wire -- fully compatible with the free tier, just make sure
    `fastembed` is installed alongside `qdrant-client` (see requirements.txt
    / requirements-local.txt).

    For local/self-hosted Docker Qdrant instead of Qdrant Cloud, you'd swap
    this single function for `QdrantClient(url="http://localhost:6333")` --
    nothing else in the pipeline changes, which is the point of isolating
    this in one place.
    """
    if not config.QDRANT_URL or not config.QDRANT_API_KEY:
        raise EnvironmentError(
            "QDRANT_URL and QDRANT_API_KEY must be set (env vars / .env / Streamlit secrets). "
            "Create a free cluster at https://cloud.qdrant.io"
        )
    return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)


def create_schema(client: QdrantClient, recreate: bool = False):
    """
    Define both collections. The PARENT collection only needs a dense
    vector (we fetch it by payload filter, never search it directly). The
    CHILD collection needs BOTH a dense vector (our bge embeddings) and a
    sparse vector (BM25, server-side) since that's what hybrid_search()
    queries against.

    IMPORTANT: unlike some other vector DBs, Qdrant does NOT automatically
    index payload fields just because you filter on them later -- you must
    explicitly call create_payload_index() for every field you intend to
    filter on, or filtering raises a 400 "Index required but not found"
    error at query time. We create indexes here, once, right after the
    collections themselves, for every field actually used in a filter
    elsewhere in this module:
      - parent collection: `chunk_id` (used by get_parent_by_id's lookup)
      - child collection:  `document_type` (used by hybrid_search's
        metadata filtering) and `parent_chunk_id` (not currently filtered
        on directly, but indexed defensively since it's a natural future
        filter target and the cost is negligible at this scale).
    """
    if recreate:
        for name in (config.QDRANT_COLLECTION_NAME, config.QDRANT_CHILD_COLLECTION_NAME):
            if client.collection_exists(name):
                client.delete_collection(name)

    if not client.collection_exists(config.QDRANT_COLLECTION_NAME):
        client.create_collection(
            collection_name=config.QDRANT_COLLECTION_NAME,
            vectors_config={
                "dense": models.VectorParams(size=config.EMBEDDING_DIM, distance=models.Distance.COSINE),
            },
        )
        client.create_payload_index(
            collection_name=config.QDRANT_COLLECTION_NAME,
            field_name="chunk_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    if not client.collection_exists(config.QDRANT_CHILD_COLLECTION_NAME):
        client.create_collection(
            collection_name=config.QDRANT_CHILD_COLLECTION_NAME,
            vectors_config={
                "dense": models.VectorParams(size=config.EMBEDDING_DIM, distance=models.Distance.COSINE),
            },
            sparse_vectors_config={
                # IDF modifier: required for correct BM25 scoring -- Qdrant
                # maintains the corpus-level Inverse Document Frequency
                # statistics at the collection level and applies them
                # automatically at query time.
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF),
            },
        )
        client.create_payload_index(
            collection_name=config.QDRANT_CHILD_COLLECTION_NAME,
            field_name="document_type",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        client.create_payload_index(
            collection_name=config.QDRANT_CHILD_COLLECTION_NAME,
            field_name="parent_chunk_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    print("Schema ready:", config.QDRANT_COLLECTION_NAME, "+", config.QDRANT_CHILD_COLLECTION_NAME)


def _chunk_to_payload(chunk: Chunk) -> dict:
    payload = {
        "chunk_id": chunk.metadata.chunk_id,
        "text": chunk.text,
        "source_file": chunk.metadata.source_file,
        "document_type": chunk.metadata.document_type,
        "section_heading": chunk.metadata.section_heading or "",
        "page_start": chunk.metadata.page_start,
        "page_end": chunk.metadata.page_end,
        "chunk_index": chunk.metadata.chunk_index,
    }
    if chunk.metadata.parent_chunk_id:
        payload["parent_chunk_id"] = chunk.metadata.parent_chunk_id
    return payload


def index_chunks(
    client: QdrantClient,
    parent_chunks: list[Chunk],
    child_chunks: list[Chunk],
    parent_embeddings: np.ndarray,
    child_embeddings: np.ndarray,
):
    """
    Bulk-insert chunks into Qdrant using upsert with precomputed dense
    vectors (parent + child) and server-side-computed BM25 sparse vectors
    (child only, via a `models.Document` query that Qdrant/FastEmbed
    converts to a sparse vector during upsert). Batching points into a
    single `upsert` call per collection is far faster than inserting one
    point at a time -- the standard pattern at production scale.

    First-run note: the FIRST time this runs, `fastembed` downloads the
    small "Qdrant/bm25" model files from Hugging Face (a few MB, one-time,
    cached locally afterward). This requires outbound internet access to
    huggingface.co -- if you're behind a restrictive corporate firewall or
    a sandboxed environment that blocks that domain, this call will fail
    with a "Could not load model ... from any source" error. That's a
    network/environment issue, not a bug in this code.
    """
    parent_points = [
        models.PointStruct(
            id=_chunk_id_to_point_id(chunk.metadata.chunk_id),
            vector={"dense": vector.tolist()},
            payload=_chunk_to_payload(chunk),
        )
        for chunk, vector in zip(parent_chunks, parent_embeddings)
    ]
    client.upsert(collection_name=config.QDRANT_COLLECTION_NAME, points=parent_points)

    child_points = [
        models.PointStruct(
            id=_chunk_id_to_point_id(chunk.metadata.chunk_id),
            vector={
                "dense": vector.tolist(),
                # Server-side BM25 sparse encoding: Qdrant/FastEmbed turns
                # this text into a sparse vector at upsert time, using the
                # same "Qdrant/bm25" model we query with later.
                "sparse": models.Document(text=chunk.text, model="Qdrant/bm25"),
            },
            payload=_chunk_to_payload(chunk),
        )
        for chunk, vector in zip(child_chunks, child_embeddings)
    ]
    client.upsert(collection_name=config.QDRANT_CHILD_COLLECTION_NAME, points=child_points)

    print(f"Indexed {len(parent_chunks)} parent chunks + {len(child_chunks)} child chunks.")


def hybrid_search(
    client: QdrantClient,
    query_text: str,
    query_vector: np.ndarray,
    top_k: int = config.TOP_K_RETRIEVAL,
    document_type_filter: str | None = None,
) -> list[dict]:
    """
    Run HYBRID SEARCH (dense + BM25 sparse, fused via RRF) against the
    CHILD collection's Universal Query API.

    We prefetch top_k*2 candidates from EACH retrieval method (dense and
    sparse) before fusing -- prefetching more than top_k from each side
    gives RRF a wider pool to find genuine cross-method agreement in,
    rather than only fusing two already-truncated top_k lists.

    document_type_filter lets us scope to one document only -- this is the
    METADATA FILTERING technique requested: e.g. if a query is detected as
    IT-related, restrict search to "IT Security Policy" only, reducing
    cross-document noise. Implemented as a Qdrant payload filter applied
    to BOTH prefetch stages, so filtering narrows the candidate pool before
    fusion, not after.
    """
    qdrant_filter = None
    if document_type_filter:
        qdrant_filter = models.Filter(
            must=[models.FieldCondition(key="document_type", match=models.MatchValue(value=document_type_filter))]
        )

    prefetch_limit = top_k * 2

    response = client.query_points(
        collection_name=config.QDRANT_CHILD_COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=query_vector.tolist(),
                using="dense",
                limit=prefetch_limit,
                filter=qdrant_filter,
            ),
            models.Prefetch(
                query=models.Document(text=query_text, model="Qdrant/bm25"),
                using="sparse",
                limit=prefetch_limit,
                filter=qdrant_filter,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )

    results = []
    for point in response.points:
        payload = point.payload
        results.append({
            "chunk_id": payload["chunk_id"],
            "text": payload["text"],
            "parent_chunk_id": payload.get("parent_chunk_id"),
            "source_file": payload["source_file"],
            "document_type": payload["document_type"],
            "section_heading": payload.get("section_heading"),
            "page_start": payload["page_start"],
            "page_end": payload["page_end"],
            "score": point.score,
        })
    return results


def get_parent_by_id(client: QdrantClient, parent_chunk_id: str) -> dict | None:
    """
    Fetch the FULL parent chunk text by its chunk_id. Used by the
    parent-child retriever to "expand" a small matched child chunk into
    its larger parent before handing context to the LLM.

    We look up by the `chunk_id` PAYLOAD field (not the Qdrant point ID
    directly) via `scroll` with a filter -- this keeps the lookup
    interface consistent with how chunk_id is used everywhere else in the
    pipeline, even though internally we could also recompute the UUID5
    point ID directly. Using a payload filter here also means this
    function still works unmodified if point-ID generation ever changes.
    """
    results, _ = client.scroll(
        collection_name=config.QDRANT_COLLECTION_NAME,
        scroll_filter=models.Filter(
            must=[models.FieldCondition(key="chunk_id", match=models.MatchValue(value=parent_chunk_id))]
        ),
        limit=1,
        with_payload=True,
    )
    if not results:
        return None
    payload = results[0].payload
    return {
        "chunk_id": payload["chunk_id"],
        "text": payload["text"],
        "source_file": payload["source_file"],
        "document_type": payload["document_type"],
        "section_heading": payload.get("section_heading"),
        "page_start": payload["page_start"],
        "page_end": payload["page_end"],
    }
