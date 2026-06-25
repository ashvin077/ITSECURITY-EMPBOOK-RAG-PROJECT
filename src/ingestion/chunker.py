from dataclasses import dataclass

from src.ingestion.loader import PageDocument
from src.ingestion.metadata import build_chunk_metadata, ChunkMetadata
from src import config


_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


@dataclass
class Chunk:
    text: str
    metadata: ChunkMetadata


def _recursive_split_with_offsets(
    text: str, chunk_size: int, overlap: int, separators: list[str], base_offset: int = 0
) -> list[tuple[str, int, int]]:
    """
    Core recursive splitting algorithm (same idea as LangChain's
    RecursiveCharacterTextSplitter, implemented from scratch so the logic
    is fully visible/explainable).

    Returns (chunk_text, start_offset, end_offset) tuples where offsets are
    positions WITHIN THE ORIGINAL TEXT PASSED TO THE TOP-LEVEL CALL (tracked
    via base_offset through recursion). Tracking real offsets directly
    rather than re-finding chunk text in the source string after the fact
    avoids a whole class of bugs where overlap-stitched or recursively-split
    text no longer appears verbatim at a findable position (string search
    after reconstruction is fragile; offset bookkeeping during construction
    is not).
    """
    if len(text) <= chunk_size:
        return [(text, base_offset, base_offset + len(text))] if text.strip() else []

    separator = separators[0]
    remaining_separators = separators[1:]

    if separator == "":
        # Last resort: hard character split with overlap.
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunks.append((text[start:end], base_offset + start, base_offset + end))
            if end == len(text):
                break
            start = end - overlap
        return chunks

    parts = text.split(separator)
    # Precompute each part's start offset within `text` so we can recover
    # true positions after regrouping parts into chunks below.
    part_offsets = []
    cursor = 0
    for part in parts:
        part_offsets.append(cursor)
        cursor += len(part) + len(separator)

    chunks = []  # list of (text, start_offset, end_offset)
    current = ""
    current_start = None

    for part, part_start in zip(parts, part_offsets):
        candidate = current + separator + part if current else part
        if len(candidate) <= chunk_size:
            if current_start is None:
                current_start = part_start
            current = candidate
        else:
            if current:
                chunks.append((current, base_offset + current_start, base_offset + current_start + len(current)))
            if len(part) > chunk_size:
                # This single part is still too big -- recurse with the
                # next, more aggressive separator, offset relative to this part's position.
                if remaining_separators:
                    chunks.extend(
                        _recursive_split_with_offsets(
                            part, chunk_size, overlap, remaining_separators, base_offset + part_start
                        )
                    )
                else:
                    chunks.append((part, base_offset + part_start, base_offset + part_start + len(part)))
                current = ""
                current_start = None
            else:
                current = part
                current_start = part_start

    if current:
        chunks.append((current, base_offset + current_start, base_offset + current_start + len(current)))

    # Apply overlap: extend each chunk's logical start backward by `overlap`
    # characters (re-reading from the ORIGINAL text via offsets, not by
    # string-stitching) so the returned text always matches text at
    # [start_offset:end_offset] exactly -- keeping offsets trustworthy.
    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            _, prev_start, prev_end = overlapped[-1] if i == 1 else chunks[i]
            _, _, this_chunk_actual_start = (None, None, chunks[i][1])
            new_start = max(chunks[i][1] - overlap, chunks[i - 1][1])
            new_text = text[new_start - base_offset: chunks[i][2] - base_offset]
            overlapped.append((new_text, new_start, chunks[i][2]))
        return overlapped

    return chunks


def _recursive_split(text: str, chunk_size: int, overlap: int, separators: list[str]) -> list[str]:
    """Convenience wrapper returning plain text chunks (offsets discarded)."""
    return [t for t, _, _ in _recursive_split_with_offsets(text, chunk_size, overlap, separators)]


def chunk_pages(
    pages: list[PageDocument],
    chunk_size: int,
    overlap: int,
) -> list[tuple[str, int, int]]:
    """
    Chunk a list of pages, tracking which page(s) each chunk spans.
    Returns list of (chunk_text, page_start, page_end) tuples.
    """
    full_text = ""
    offset_to_page = []  # parallel list: offset_to_page[i] = page number at char i

    for page in pages:
        start_offset = len(full_text)
        full_text += page.text + "\n\n"
        offset_to_page.extend([page.page_number] * (len(full_text) - start_offset))

    raw_chunks = _recursive_split_with_offsets(full_text, chunk_size, overlap, _SEPARATORS)

    results = []
    for raw_text, start_idx, end_idx in raw_chunks:
        stripped = raw_text.strip()
        if not stripped:
            continue

        clamped_end = min(end_idx - 1, len(offset_to_page) - 1)
        clamped_start = min(start_idx, len(offset_to_page) - 1)
        page_start = offset_to_page[clamped_start] if offset_to_page else pages[0].page_number
        page_end = offset_to_page[clamped_end] if clamped_end >= 0 else page_start

        results.append((stripped, page_start, page_end))

    return results


def build_parent_child_chunks(pages: list[PageDocument], source_file: str) -> tuple[list[Chunk], list[Chunk]]:
    """
    Builds the full parent-child chunk hierarchy for one document's pages.

    Returns (parent_chunks, child_chunks). Each child_chunk's metadata
    carries parent_chunk_id pointing to the parent it was split from --
    this is the link that parent_child.py's retriever uses at query time
    to "expand" a matched child back up to its parent.
    """
    parent_tuples = chunk_pages(pages, config.PARENT_CHUNK_SIZE, config.PARENT_CHUNK_OVERLAP)

    parent_chunks: list[Chunk] = []
    child_chunks: list[Chunk] = []

    for p_idx, (parent_text, p_start, p_end) in enumerate(parent_tuples):
        parent_meta = build_chunk_metadata(
            source_file=source_file,
            chunk_text=parent_text,
            chunk_index=p_idx,
            page_start=p_start,
            page_end=p_end,
            chunk_level="parent",
        )
        parent_chunks.append(Chunk(text=parent_text, metadata=parent_meta))

        # Spliting this parent further into children. Reuse the same
        # page range as the parent since children always fall within
        # their parent's page span (cheap and accurate enough, exact
        # per-child page tracking would require re-running the offset
        # mapping, which isn't worth the complexity here).
        child_tuples = _recursive_split(
            parent_text, config.CHILD_CHUNK_SIZE, config.CHILD_CHUNK_OVERLAP, _SEPARATORS
        )
        for c_idx, child_text in enumerate(child_tuples):
            stripped = child_text.strip()
            if not stripped:
                continue
            child_meta = build_chunk_metadata(
                source_file=source_file,
                chunk_text=stripped,
                chunk_index=c_idx,
                page_start=p_start,
                page_end=p_end,
                chunk_level="child",
                parent_chunk_id=parent_meta.chunk_id,
            )
            child_chunks.append(Chunk(text=stripped, metadata=child_meta))

    return parent_chunks, child_chunks
