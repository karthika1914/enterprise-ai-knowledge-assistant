"""Tests for PDF validation, hashing, extraction, duplicates and loading."""

import shutil

import pymupdf
import pytest

from app.ingestion.document_loader import load_pdf, load_pdfs
from app.ingestion.pdf_loader import extract_pages
from app.ingestion.registry import DocumentRegistry
from app.ingestion.validation import (
    PDFValidationError,
    compute_file_hash,
    validate_pdf,
)


def make_pdf(path, pages=("Hello page one", "Second page text")):
    """Create a small real PDF. An empty string makes a page with no text."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


# ---------- extraction ----------

def test_extract_pages_keeps_page_numbers(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf")
    pages = extract_pages(pdf, doc_id="abc123")

    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert pages[1].page_number == 2
    assert "Hello page one" in pages[0].text
    assert pages[0].doc_id == "abc123"
    assert pages[0].filename == "a.pdf"


# ---------- validation ----------

def test_validate_accepts_good_pdf(tmp_path):
    pdf = make_pdf(tmp_path / "good.pdf")
    assert validate_pdf(pdf) == 2


def test_validate_rejects_missing_file(tmp_path):
    with pytest.raises(PDFValidationError, match="not found"):
        validate_pdf(tmp_path / "missing.pdf")


def test_validate_rejects_wrong_extension(tmp_path):
    txt = tmp_path / "notes.txt"
    txt.write_text("hello")
    with pytest.raises(PDFValidationError, match="Only .pdf"):
        validate_pdf(txt)


def test_validate_rejects_empty_file(tmp_path):
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    with pytest.raises(PDFValidationError, match="empty"):
        validate_pdf(empty)


def test_validate_rejects_oversized_file(tmp_path):
    pdf = make_pdf(tmp_path / "big.pdf")
    with pytest.raises(PDFValidationError, match="larger than"):
        validate_pdf(pdf, max_size_mb=0)


def test_validate_rejects_fake_pdf(tmp_path):
    fake = tmp_path / "fake.pdf"
    fake.write_bytes(b"this is not a pdf")
    with pytest.raises(PDFValidationError, match="real PDF"):
        validate_pdf(fake)


def test_validate_rejects_password_protected(tmp_path):
    pdf = make_pdf(tmp_path / "locked_source.pdf")
    locked = tmp_path / "locked.pdf"
    doc = pymupdf.open(str(pdf))
    doc.save(
        str(locked),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="user",
        owner_pw="owner",
    )
    doc.close()
    with pytest.raises(PDFValidationError, match="password"):
        validate_pdf(locked)


# ---------- hashing ----------

def test_hash_ignores_filename(tmp_path):
    original = make_pdf(tmp_path / "original.pdf")
    copy = tmp_path / "renamed.pdf"
    shutil.copy(original, copy)
    assert compute_file_hash(original) == compute_file_hash(copy)


def test_hash_changes_with_content(tmp_path):
    first = make_pdf(tmp_path / "one.pdf", pages=("Alpha",))
    second = make_pdf(tmp_path / "two.pdf", pages=("Beta",))
    assert compute_file_hash(first) != compute_file_hash(second)


# ---------- loading ----------

def test_load_pdf_then_duplicate(tmp_path):
    registry = DocumentRegistry(tmp_path / "registry.json")
    original = make_pdf(tmp_path / "original.pdf")
    copy = tmp_path / "copy.pdf"
    shutil.copy(original, copy)

    first = load_pdf(original, registry)
    second = load_pdf(copy, registry)

    assert first.status == "loaded"
    assert len(first.pages) == 2
    assert second.status == "duplicate"
    assert second.doc_id == first.doc_id


def test_scanned_pdf_is_rejected(tmp_path):
    registry = DocumentRegistry(tmp_path / "registry.json")
    blank = make_pdf(tmp_path / "scan.pdf", pages=("", ""))

    result = load_pdf(blank, registry)

    assert result.status == "failed"
    assert "No extractable text" in result.message
    assert registry.all_documents() == []  # failed files are never registered


def test_one_bad_file_does_not_stop_others(tmp_path):
    registry = DocumentRegistry(tmp_path / "registry.json")
    good = make_pdf(tmp_path / "good.pdf")
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")

    results = load_pdfs([bad, good], registry)

    assert [r.status for r in results] == ["failed", "loaded"]


# ---------- registry ----------

def test_registry_survives_restart(tmp_path):
    path = tmp_path / "registry.json"
    registry = DocumentRegistry(path)
    registry.add("hash123", "doc123", "file.pdf", 5)

    reopened = DocumentRegistry(path)

    assert reopened.get("hash123")["doc_id"] == "doc123"