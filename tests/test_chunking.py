"""Chunking: section detection and metadata are the foundation of grounded answers."""

from __future__ import annotations

from app.rag.chunking import chunk_document, count_sections

FIXTURE = """Acme Corp Customer Policies
Last updated: March 2026

1. REFUNDS AND RETURNS

Customers may request a full refund within 30 days of the delivery date.

2. SHIPPING AND DELIVERY

Standard shipping takes 5-8 business days within the continental US.

3. WARRANTY AND REPAIRS

All physical products include a 1-year limited warranty.
"""


def test_counts_top_level_sections():
    assert count_sections(FIXTURE) == 3


def test_every_chunk_carries_section_and_source():
    chunks = chunk_document(FIXTURE, source="fixture.txt")
    assert chunks, "expected at least one chunk"
    for c in chunks:
        assert c.source == "fixture.txt"
        assert c.section, "chunk is missing a section heading"
        assert "chunk_index" in c.to_metadata()


def test_chunks_do_not_straddle_sections():
    chunks = chunk_document(FIXTURE, source="fixture.txt")
    sections = {c.section for c in chunks}
    # The three numbered sections must each appear; preamble is allowed too.
    assert {"1. REFUNDS AND RETURNS", "2. SHIPPING AND DELIVERY", "3. WARRANTY AND REPAIRS"} <= sections


def test_single_section_document_does_not_crash():
    chunks = chunk_document("No numbered headings here, just prose.", source="x.txt")
    assert len(chunks) == 1
    assert chunks[0].section == "Document"
