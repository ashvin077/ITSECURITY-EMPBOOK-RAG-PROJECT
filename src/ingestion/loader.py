from dataclasses import dataclass, field
import re
import fitz  # PyMuPDF


@dataclass
class PageDocument:
    """Represents one page of a PDF with its raw text and page-level metadata."""
    page_number: int          # 1-indexed, human-friendly for citations
    text: str
    source_file: str
    total_pages: int
    metadata: dict = field(default_factory=dict)


def clean_text(text: str):
    """ This function is for cleaning the text in raw documents. 
    Not heavily clean the text, instead lightly clean to preserve meaningful structure of policies. 

    Args:
        text (str): It takes string as a input
    
    Returns: (str)
    """
    text = re.sub(r"\n{3,}", "\n\n", text)          # collapse excess blank lines
    text = re.sub(r"[ \t]{2,}", " ", text)            # collapse repeated spaces/tabs
    text = re.sub(r"-\n(?=[a-z])", "", text)          # rejoin hyphenated line-wraps
    return text.strip()


def load_pdf(file_path: str):
    """
    Load a single pdf and return one PageDocument per page.
    
    Returns a list rather than one giant string because page-level
    granularity is what lets us attach accurate page numbers to metadata
    later -- this is the foundation that makes "cite your source" possible.
    """
    doc = fitz.open(file_path)
    source_file = file_path.split("/")[-1]
    total_pages = doc.page_count
    
    pages = []
    for i, page in enumerate(doc):
        raw_text = page.get_text("text")
        cleaned = clean_text(raw_text)
        
        if not cleaned:
            continue
        
        pages.append(
            PageDocument(
                page_number= i+1,
                text=cleaned,
                source_file=source_file,
                total_pages=total_pages
            )
        )
    
    doc.close()
    return pages


def load_pdfs_from_directory(directory_path: str):
    """
    Load every PDF in a directory, and it loads all uniformly. 
    Returns: List
    """
    import os
    
    all_pages = []
    pdf_files = sorted(f for f in os.listdir(directory_path) if f.lower().endswith(".pdf"))
    
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {directory_path}. "
            f"Place IT-Security-Policy.pdf and Sample-Employee-Handbook.pdf there."
        )

    for fname in pdf_files:
        full_path = os.path.join(directory_path, fname)
        pages = load_pdf(full_path)
        print(f"Loaded '{fname}': {len(pages)} non-empty pages")
        all_pages.extend(pages)

    return all_pages
