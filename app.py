import streamlit as st

from src import config
from src.embeddings.embedder import Embedder
from src.retrieval import vector_store
from src.retrieval.reranker import Reranker
from src.generation.generator import InferenceAPIGenerator
from src.pipeline import run_rag_pipeline


st.set_page_config(page_title="Policy RAG Assistant", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder():
    return Embedder(device="cpu")  # Streamlit Cloud free tier has no GPU


@st.cache_resource(show_spinner="Loading reranker model...")
def load_reranker():
    return Reranker()


@st.cache_resource(show_spinner="Connecting to Qdrant...")
def load_qdrant_client():
    return vector_store.get_client()


@st.cache_resource(show_spinner="Connecting to generation models...")
def load_generators():
    main_gen = InferenceAPIGenerator(config.HF_INFERENCE_GENERATION_MODEL)
    small_gen = InferenceAPIGenerator(config.HF_INFERENCE_QUERY_REWRITE_MODEL)
    return main_gen, small_gen


def main():
    st.title("Policy Document RAG Assistant")
    st.caption(
        "Hybrid search (BM25 + vector) + multi-query expansion + cross-encoder "
        "reranking + parent-child retrieval + contextual compression, over an "
        "IT Security Policy and Employee Handbook."
    )

    with st.sidebar:
        st.header("Retrieval Settings")
        doc_filter_choice = st.selectbox(
            "Restrict search to:",
            ["All documents", "IT Security Policy", "Employee Handbook"],
        )
        use_multi_query = st.checkbox("Multi-query expansion", value=True)
        use_compression = st.checkbox("Contextual compression", value=True)
        show_trace = st.checkbox("Show retrieval debug trace", value=False)

        st.divider()
        st.markdown(
            "**Stack:** Weaviate Cloud · BAAI/bge-base-en-v1.5 · "
            "cross-encoder/ms-marco-MiniLM-L-6-v2 · Qwen2.5-7B-Instruct "
            "(via HF Inference API)"
        )

    query = st.text_input(
        "Ask a question about IT security policy or employee handbook topics:",
        placeholder="e.g. What is the process for reporting a lost company laptop?",
    )

    if not query:
        st.info("Type a question above to get started.")
        return

    document_type_filter = None if doc_filter_choice == "All documents" else doc_filter_choice

    try:
        client = load_qdrant_client()
        embedder = load_embedder()
        reranker = load_reranker()
        main_gen, small_gen = load_generators()
    except EnvironmentError as e:
        st.error(f"Configuration error: {e}")
        return

    with st.spinner("Retrieving and generating answer..."):
        try:
            result = run_rag_pipeline(
                query=query,
                client=client,
                embedder=embedder,
                reranker=reranker,
                small_llm_generate_fn=lambda p: small_gen.generate(p),
                main_llm_generate_fn=lambda p: main_gen.generate(p, system_prompt=config.SYSTEM_PROMPT),
                document_type_filter=document_type_filter,
                use_multi_query=use_multi_query,
                use_contextual_compression=use_compression,
            )
        except Exception as e:
            st.error(f"Pipeline error: {e}")
            return

    st.subheader("Answer")
    st.write(result["answer"])

    st.subheader("Sources used")
    for ctx in result["final_contexts"]:
        heading = ctx.get("section_heading") or "N/A"
        with st.expander(f"{ctx['document_type']} — pages {ctx['page_start']}–{ctx['page_end']} — {heading}"):
            st.write(ctx["text"])

    if show_trace:
        st.subheader("🔍 Debug trace")
        st.json({
            "query_variants": result["query_variants"],
            "num_candidates_after_hybrid_search": result["num_candidates_after_hybrid_search"],
            "reranked_children": [
                {
                    "text": c["text"][:120] + "...",
                    "rerank_score": round(c["rerank_score"], 3),
                    "source": c["source_file"],
                    "page": f"{c['page_start']}-{c['page_end']}",
                }
                for c in result["reranked_children"]
            ],
        })


if __name__ == "__main__":
    main()
