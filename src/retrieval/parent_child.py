from src.retrieval.vector_store import get_parent_by_id
from qdrant_client import QdrantClient


def expand_to_parents(client: QdrantClient, reranked_children: list[dict]) -> list[dict]:
    """
    Map each reranked CHILD chunk to its PARENT chunk's full text.
    De-duplicates: if two different child chunks both belong to the same
    parent (common when a parent has several relevant children), we only
    include that parent once, to avoid feeding the LLM the same text twice.
    """
    seen_parent_ids = set()
    expanded = []

    for child in reranked_children:
        parent_id = child.get("parent_chunk_id")
        if not parent_id or parent_id in seen_parent_ids:
            continue
        parent = get_parent_by_id(client, parent_id)
        if parent is None:
            # Fall back to the child's own text if the parent lookup
            # somehow fails (e.g. data inconsistency) -- never let a
            # missing parent silently drop a relevant result entirely.
            parent = {
                "text": child["text"],
                "source_file": child["source_file"],
                "document_type": child["document_type"],
                "section_heading": child.get("section_heading"),
                "page_start": child["page_start"],
                "page_end": child["page_end"],
            }
        parent["child_rerank_score"] = child.get("rerank_score")
        expanded.append(parent)
        seen_parent_ids.add(parent_id)

    return expanded


COMPRESSION_PROMPT_TEMPLATE = """Below is an excerpt from a company policy document, followed by a user question.
Extract ONLY the sentences from the excerpt that are directly relevant to answering the question. Copy them exactly, do not paraphrase. If nothing in the excerpt is relevant, respond with exactly: NOT_RELEVANT

Excerpt:
\"\"\"
{text}
\"\"\"

Question: {query}

Relevant sentences:"""


def compress_chunk(query: str, chunk_text: str, llm_generate_fn) -> str | None:
    """
    Returns the compressed (extracted) text, or None if the model judged
    the whole chunk irrelevant. llm_generate_fn follows the same
    (str) -> str contract as in multi_query.py, for the same reason: this
    module shouldn't care whether the small model is running locally in
    VS Code or via an API call from the deployed Streamlit app.
    """
    prompt = COMPRESSION_PROMPT_TEMPLATE.format(text=chunk_text, query=query)
    result = llm_generate_fn(prompt).strip()

    if not result or "NOT_RELEVANT" in result.upper():
        return None
    return result


def compress_contexts(query: str, parent_chunks: list[dict], llm_generate_fn) -> list[dict]:
    """
    Apply contextual compression across all expanded parent chunks.
    Chunks that compress down to nothing relevant are dropped entirely --
    if reranking + expansion still surfaced a genuinely irrelevant parent,
    we shouldn't force it into the final prompt just because it made it
    this far through the pipeline.
    """
    compressed = []
    for chunk in parent_chunks:
        extracted = compress_chunk(query, chunk["text"], llm_generate_fn)
        if extracted is not None:
            new_chunk = dict(chunk)
            new_chunk["original_text"] = chunk["text"]
            new_chunk["text"] = extracted
            compressed.append(new_chunk)
    return compressed
