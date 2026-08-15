"""HTML parsing and section-aware chunking."""

import re
import tiktoken
from typing import Optional
from dataclasses import dataclass

from bs4 import BeautifulSoup


@dataclass
class FilingChunk:
    """A chunk of filing text with section metadata."""

    section: str
    section_title: str
    text: str
    token_count: int


# 10-K/10-Q item patterns per SEC guidelines. The separator is [\s\.]+ because
# text extraction puts a newline between the item number and its title
# (e.g. "Item 1A.\nRisk Factors").
SECTION_PATTERNS = {
    "Item 1A": r"Item\s+1A[\s\.]+Risk Factors",
    "Item 1": r"Item\s+1[\s\.]+Business",
    "Item 1B": r"Item\s+1B[\s\.]+Unresolved Staff Comments",
    "Item 1C": r"Item\s+1C[\s\.]+Cybersecurity",
    "Item 2": r"Item\s+2[\s\.]+Properties",
    "Item 3": r"Item\s+3[\s\.]+Legal Proceedings",
    "Item 4": r"Item\s+4[\s\.]+Mine Safety Disclosures",
    "Item 5": r"Item\s+5[\s\.]+Market for Registrant",
    "Item 6": r"Item\s+6[\s\.]+(Selected Financial Data|\[?Reserved)",
    "Item 7": r"Item\s+7[\s\.]+Management.{0,3}s Discussion",
    "Item 7A": r"Item\s+7A[\s\.]+Quantitative",
    "Item 8": r"Item\s+8[\s\.]+Financial Statements",
    "Item 9": r"Item\s+9[\s\.]+Changes in",
    "Item 9A": r"Item\s+9A[\s\.]+Controls and Procedures",
    "Item 9B": r"Item\s+9B[\s\.]+Other Information",
    "Item 10": r"Item\s+10[\s\.]+Directors",
    "Item 11": r"Item\s+11[\s\.]+Executive Compensation",
    "Item 12": r"Item\s+12[\s\.]+Security Ownership",
    "Item 13": r"Item\s+13[\s\.]+Certain Relationships",
    "Item 14": r"Item\s+14[\s\.]+Principal Accounting",
    "Item 15": r"Item\s+15[\s\.]+Exhibits",
}


def clean_html(html_text: str) -> str:
    """Clean HTML from filing text, preserving structure.

    Modern SEC primary documents are inline XBRL (iXBRL): XHTML with machine-
    readable tagging woven in. The ``ix:header`` block and ``xbrli:``/``link:``
    elements are pure metadata (contexts, units, taxonomy references) that are
    invisible when rendered, so drop them before extracting text. The visible
    ``ix:nonFraction``/``ix:nonNumeric`` value tags are left alone — get_text
    keeps their rendered contents in place.
    """
    soup = BeautifulSoup(html_text, "lxml")

    for tag in soup(["script", "style", "meta", "link"]):
        tag.decompose()

    # iXBRL metadata containers (namespace tags are lowercased by the parser)
    for tag in soup.find_all(["ix:header", "ix:hidden"]):
        tag.decompose()
    for tag in soup.find_all(re.compile(r"^(xbrli|xbrldi|link):")):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join([l for l in lines if l])

    return text


def split_by_sections(text: str) -> list[tuple[str, str, str]]:
    """Split filing text by known sections.

    Returns list of (section_id, section_title, section_text) tuples.
    """
    sections = []
    section_starts = []

    for section_id, pattern in SECTION_PATTERNS.items():
        matches = list(re.finditer(pattern, text, re.IGNORECASE))
        for match in matches:
            section_starts.append((match.start(), section_id, match.group()))

    section_starts.sort()

    if not section_starts:
        return [("Unknown", "Unknown", text)]

    for i, (start, section_id, title) in enumerate(section_starts):
        end = section_starts[i + 1][0] if i + 1 < len(section_starts) else len(text)
        section_text = text[start:end].strip()
        if section_text:
            sections.append((section_id, title.strip(), section_text))

    return sections


def chunk_text(text: str, max_tokens: int = 512, overlap_tokens: int = 50) -> list[FilingChunk]:
    """Split text into token-bounded chunks with overlap.

    Args:
        text: The text to chunk
        max_tokens: Maximum tokens per chunk
        overlap_tokens: Tokens to overlap between chunks

    Returns:
        List of FilingChunk objects
    """
    encoder = tiktoken.get_encoding("cl100k_base")
    chunks = []

    sections = split_by_sections(text)

    for section_id, section_title, section_text in sections:
        tokens = encoder.encode(section_text)

        if len(tokens) <= max_tokens:
            chunk_text = section_text
            chunks.append(
                FilingChunk(
                    section=section_id,
                    section_title=section_title,
                    text=chunk_text,
                    token_count=len(tokens),
                )
            )
        else:
            start = 0
            while start < len(tokens):
                end = min(start + max_tokens, len(tokens))
                chunk_tokens = tokens[start:end]
                chunk_text = encoder.decode(chunk_tokens)

                chunks.append(
                    FilingChunk(
                        section=section_id,
                        section_title=section_title,
                        text=chunk_text,
                        token_count=len(chunk_tokens),
                    )
                )

                # Stop once this window reached the end; otherwise the next
                # window would re-clamp to the same end and spin forever.
                if end >= len(tokens):
                    break
                start = end - overlap_tokens

    return chunks


def chunk_section_text(
    text: str,
    section: str,
    section_title: str,
    max_tokens: int = 512,
    overlap_tokens: int = 50,
    min_chunk_tokens: int = 20,
) -> list[FilingChunk]:
    """Token-chunk a single, already-identified section.

    Unlike ``chunk_text``, this skips section-header detection — the caller
    already knows the section (e.g. MD&A fetched from a dedicated endpoint), so
    the whole text is windowed under that one label.
    """
    encoder = tiktoken.get_encoding("cl100k_base")
    tokens = encoder.encode(text)
    chunks = []

    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunk_tokens = tokens[start:end]
        chunks.append(
            FilingChunk(
                section=section,
                section_title=section_title,
                text=encoder.decode(chunk_tokens),
                token_count=len(chunk_tokens),
            )
        )
        if end >= len(tokens):
            break
        start = end - overlap_tokens

    return [c for c in chunks if c.token_count >= min_chunk_tokens]


def parse_filing(
    html_content: str,
    max_chunk_tokens: int = 512,
    min_chunk_tokens: int = 20,
) -> list[FilingChunk]:
    """Parse a filing and return chunked sections.

    Args:
        html_content: The raw HTML content from SEC
        max_chunk_tokens: Maximum tokens per chunk
        min_chunk_tokens: Drop chunks below this size — they are table-of-
            contents entries, page numbers, and similar navigation fragments

    Returns:
        List of FilingChunk objects with section metadata
    """
    cleaned = clean_html(html_content)
    chunks = chunk_text(cleaned, max_tokens=max_chunk_tokens)
    return [c for c in chunks if c.token_count >= min_chunk_tokens]
