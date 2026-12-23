"""Tests for chunking."""

from app.ingestion.chunking import CHUNK_SIZE, chunk_pages
from app.ingestion.pdf_loader import PageText


def make_page(text, page_number=1):
    return PageText(doc_id="doc1", filename="f.pdf", page_number=page_number, text=text)


def test_no_chunk_is_too_long():
    chunks = chunk_pages([make_page("word " * 600)])
    assert len(chunks) > 1
    assert all(len(c.text) <= CHUNK_SIZE for c in chunks)


def test_page_numbers_are_kept():
    pages = [make_page("alpha " * 100, 1), make_page("beta " * 100, 2)]
    chunks = chunk_pages(pages)
    assert {c.page_number for c in chunks} == {1, 2}
    assert all(("alpha" in c.text) == (c.page_number == 1) for c in chunks)


def test_chunk_ids_are_unique():
    chunks = chunk_pages([make_page("word " * 600), make_page("other " * 600, 2)])
    assert len({c.chunk_id for c in chunks}) == len(chunks)