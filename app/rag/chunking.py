"""Section-aware chunking.

The policy document is organized as numbered top-level sections
(`1. REFUNDS AND RETURNS`, `2. SHIPPING AND DELIVERY`, ...). We split on those
headings first so a chunk never straddles two sections, then apply a character
splitter *within* each section. Every chunk carries its section heading as metadata,
which is what makes answers citable and retrieval debuggable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

# A top-level heading: start of line, a number, a dot, a space, then an UPPERCASE title.
_SECTION_RE = re.compile(r"^(\d+)\.\s+([A-Z][A-Z /&]+)\s*$", re.MULTILINE)

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120


@dataclass(frozen=True)
class Chunk:
    """A unit of text with the metadata needed to ground and cite an answer."""

    text: str
    source: str
    section: str
    chunk_index: int

    def to_metadata(self) -> dict:
        return {
            "source": self.source,
            "section": self.section,
            "chunk_index": self.chunk_index,
        }


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split raw text into (heading, body) pairs on numbered section headings.

    Text before the first heading (title, date line) is returned under "Preamble".
    """
    matches = list(_SECTION_RE.finditer(text))
    if not matches:
        return [("Document", text.strip())]

    sections: list[tuple[str, str]] = []

    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(("Preamble", preamble))

    for i, match in enumerate(matches):
        heading = f"{match.group(1)}. {match.group(2).strip()}"
        body_start = match.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        if body:
            sections.append((heading, body))

    return sections


def chunk_document(text: str, source: str) -> list[Chunk]:
    """Turn a document's raw text into section-aware, metadata-tagged chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Chunk] = []
    index = 0
    for heading, body in _split_sections(text):
        # Prepend the heading to each piece so the embedding carries section context.
        for piece in splitter.split_text(body):
            chunks.append(
                Chunk(
                    text=f"{heading}\n{piece}",
                    source=source,
                    section=heading,
                    chunk_index=index,
                )
            )
            index += 1

    return chunks


def count_sections(text: str) -> int:
    """Number of numbered top-level sections (excludes preamble)."""
    return len(list(_SECTION_RE.finditer(text)))
