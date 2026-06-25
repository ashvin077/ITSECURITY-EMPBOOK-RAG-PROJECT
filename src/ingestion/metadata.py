from dataclasses import dataclass, field
import hashlib
import re


@dataclass
class ChunkMetadata:
    source_file: str
    document_type: str          # e.g. "IT Security Policy", "Employee Handbook"
    page_start: int
    page_end: int
    section_heading: str | None
    chunk_index: int
    chunk_id: str                # stable unique id, derived from content hash
    chunk_level: str              # "parent" or "child"
    parent_chunk_id: str | None = None  # set for child chunks, links back to parent
    char_count: int = 0
    extra: dict = field(default_factory=dict)


_DOC_TYPE_PATTERNS = {
    r"it.?security": "IT Security Policy",
    r"employee.?handbook": "Employee Handbook",
}


def infer_document_type(source_file: str) -> str:
    normalized = source_file.lower()
    for pattern, label in _DOC_TYPE_PATTERNS.items():
        if re.search(pattern, normalized):
            return label
    return "Unknown Policy Document"


_HEADING_PATTERN = re.compile(
    r"^(?:SECTION\s+\d+[:.]?\s*.+|"      # SECTION 3: ACCESS CONTROL
    r"\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80}|"  # 1.2 Data Classification
    r"[A-Z][A-Z\s]{4,60})$",              # ALL CAPS HEADINGS
    re.MULTILINE,
)


def detect_section_heading(text: str) -> str | None:
    """
    Best-effort detection of the nearest section heading within a chunk of
    text. This is intentionally a regex heuristic, not a layout-aware
    parser -- for production-grade heading detection you'd use font-size /
    boldness info from PyMuPDF's get_text("dict") output instead of plain
    text. We note that as a known limitation/upgrade path.
    """
    matches = _HEADING_PATTERN.findall(text)
    if matches:
        return matches[0].strip()
    return None


def make_chunk_id(source_file: str, chunk_index: int, text: str, chunk_level: str) -> str:
    """
    Deterministic ID: same content + same position always produces the same
    ID. This matters for re-ingestion -- if you re-run the pipeline on an
    unchanged PDF, you get identical chunk_ids, so Weaviate upserts cleanly
    instead of creating duplicate vectors every time you re-run the notebook.
    """
    raw = f"{source_file}|{chunk_level}|{chunk_index}|{text[:100]}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def build_chunk_metadata(
    source_file: str,
    chunk_text: str,
    chunk_index: int,
    page_start: int,
    page_end: int,
    chunk_level: str,
    parent_chunk_id: str | None = None,
) -> ChunkMetadata:
    return ChunkMetadata(
        source_file=source_file,
        document_type=infer_document_type(source_file),
        page_start=page_start,
        page_end=page_end,
        section_heading=detect_section_heading(chunk_text),
        chunk_index=chunk_index,
        chunk_id=make_chunk_id(source_file, chunk_index, chunk_text, chunk_level),
        chunk_level=chunk_level,
        parent_chunk_id=parent_chunk_id,
        char_count=len(chunk_text),
    )
