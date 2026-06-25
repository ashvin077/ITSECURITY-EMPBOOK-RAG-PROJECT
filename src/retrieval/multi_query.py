import re


MULTI_QUERY_PROMPT_TEMPLATE = """You are helping search a company policy document database.
Given a user's question, generate {n} different versions of this question that ask the same thing in different ways. Vary the phrasing, the level of formality, and which keywords are used. Do not change the meaning.

Original question: {query}

Return ONLY the {n} rephrased questions, one per line, with no numbering, no preamble, no explanation."""


def _parse_query_variants(raw_output: str, n: int) -> list[str]:
    """
    Parse the small LLM's raw text output into a clean list of query
    strings. LLMs frequently add numbering ("1. ...") or stray quotes even
    when told not to -- we strip that defensively rather than assuming
    perfect compliance, since malformed output here should degrade
    gracefully, not crash the pipeline.
    """
    lines = [line.strip() for line in raw_output.strip().split("\n") if line.strip()]
    cleaned = []
    for line in lines:
        line = re.sub(r"^\d+[\.\)]\s*", "", line)   # strip leading "1. " / "1) "
        line = re.sub(r"^[-*]\s*", "", line)          # strip leading "- " / "* "
        line = line.strip("\"'")
        if line:
            cleaned.append(line)
    return cleaned[:n] if cleaned else []


def generate_query_variants(query: str, llm_generate_fn, n: int = 3) -> list[str]:
    """
    llm_generate_fn: a callable (str_prompt) -> str_response. We inject it
    as a parameter rather than importing a specific LLM client here, so
    this module stays agnostic to WHERE the small model runs (local
    in-process locally in VS Code vs. an HF Inference API call in the deployed app).
    See generation/generator.py for the two concrete implementations.

    Always returns the ORIGINAL query as the first element -- multi-query
    expansion should be additive on top of the user's actual question, not
    a risky replacement for it (if the rewriting model fails or hallucinates
    a bad variant, we still searched the original query at minimum).
    """
    prompt = MULTI_QUERY_PROMPT_TEMPLATE.format(n=n, query=query)
    raw_output = llm_generate_fn(prompt)
    variants = _parse_query_variants(raw_output, n)

    all_queries = [query] + [v for v in variants if v.lower() != query.lower()]
    # De-duplicate while preserving order
    seen = set()
    deduped = []
    for q in all_queries:
        key = q.lower().strip()
        if key not in seen:
            seen.add(key)
            deduped.append(q)
    return deduped
