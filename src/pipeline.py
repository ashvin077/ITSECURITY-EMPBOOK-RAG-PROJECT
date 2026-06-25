"""
Pipeline Orchestrator
======================
Ties every module together into one coherent end-to-end flow:

  user query
      │
      ▼
  multi-query generation  (multi_query.py)         -> N query variants
      │
      ▼
  hybrid search per variant  (vector_store.py)      -> candidate child chunks
      │                                                  (dense + BM25 sparse, fused via RRF)
      │
      ▼
  merge + de-duplicate candidates across variants
      │
      ▼
  cross-encoder reranking  (reranker.py)             -> top-K best child chunks
      │
      ▼
  parent-child expansion  (parent_child.py)          -> full parent chunk text
      │
      ▼
  contextual compression  (parent_child.py)          -> trimmed, query-relevant text only
      │
      ▼
  prompt assembly  (generator.py)                    -> final LLM prompt with citations
      │
      ▼
  LLM generation  (generator.py)                     -> final answer

This is intentionally a single readable function rather than a class
hierarchy / agent framework -- for a resume project, an interviewer should
be able to read this one file top-to-bottom and understand exactly what
happens at each stage, which is harder to do if the logic is hidden behind
several layers of abstraction.
"""

from src import config
from src.retrieval import vector_store, multi_query, parent_child
from src.retrieval.reranker import Reranker


def run_rag_pipeline(
    query: str,
    client,
    embedder,
    reranker: Reranker,
    small_llm_generate_fn,
    main_llm_generate_fn,
    document_type_filter: str | None = None,
    use_multi_query: bool = True,
    use_contextual_compression: bool = True,
    verbose: bool = False,
) -> dict:
    """
    Runs the full pipeline for one user query and returns a dict containing
    the final answer plus full intermediate trace (useful for a Streamlit
    "show retrieval details" debug panel, which strengthens the resume demo
    by visibly proving each advanced technique actually ran).
    """
    trace = {"query": query}

    # 1. Multi-query generation
    if use_multi_query:
        queries = multi_query.generate_query_variants(
            query, small_llm_generate_fn, n=config.NUM_MULTI_QUERIES
        )
    else:
        queries = [query]
    trace["query_variants"] = queries
    if verbose:
        print("Query variants:", queries)

    # 2. Hybrid search (dense + BM25 sparse, fused via RRF) per variant ----
    all_candidates = {}  # chunk_id -> candidate dict, deduplicated across variants
    for q in queries:
        q_vector = embedder.embed_query(q)
        results = vector_store.hybrid_search(
            client,
            query_text=q,
            query_vector=q_vector,
            top_k=config.TOP_K_RETRIEVAL,
            document_type_filter=document_type_filter,
        )
        for r in results:
            # Keep the highest-scoring occurrence if the same chunk surfaces
            # for multiple query variants.
            existing = all_candidates.get(r["chunk_id"])
            if existing is None or r["score"] > existing["score"]:
                all_candidates[r["chunk_id"]] = r

    candidates = list(all_candidates.values())
    trace["num_candidates_after_hybrid_search"] = len(candidates)
    if verbose:
        print(f"{len(candidates)} unique candidates after hybrid search across all query variants")

    # 3. Cross-encoder reranking
    reranked = reranker.rerank(query, candidates, top_k=config.TOP_K_AFTER_RERANK)
    trace["reranked_children"] = reranked
    if verbose:
        for r in reranked:
            print(f"  rerank_score={r['rerank_score']:.3f}  {r['document_type']}  p.{r['page_start']}")

    # 4. Parent-child expansion
    expanded = parent_child.expand_to_parents(client, reranked)
    trace["expanded_parents"] = expanded

    # 5. Contextual compression
    if use_contextual_compression:
        final_contexts = parent_child.compress_contexts(query, expanded, small_llm_generate_fn)
    else:
        final_contexts = expanded
    trace["final_contexts"] = final_contexts
    if verbose:
        print(f"{len(final_contexts)} context chunks remain after compression")

    # 6. Generation
    from src.generation.generator import build_rag_prompt

    prompt = build_rag_prompt(query, final_contexts)
    answer = main_llm_generate_fn(prompt)
    trace["prompt"] = prompt
    trace["answer"] = answer

    return trace
