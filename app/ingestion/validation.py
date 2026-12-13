"""Validate uploaded PDFs and compute content hashes."""

import hashlib
from pathlib import Path

import pymupdf

MAX_FILE_SIZE_MB = 50
PDF_MAGIC_BYTES = b"%PDF-"


class PDFValidationError(Exception):
    """Raised when a file cannot be accepted as a usable PDF."""


def compute_file_hash(pdf_path: str | Path) -> str:
    """Return the SHA-256 fingerprint of a file's contents."""
    sha256 = hashlib.sha256()
    with open(pdf_path, "rb") as f:
        # Read in 1 MB blocks so large files never load fully into memory.
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(block)
    return sha256.hexdigest()


def validate_pdf(pdf_path: str | Path, max_size_mb: int = MAX_FILE_SIZE_MB) -> int:
    """Check that a file is a usable PDF. Returns the page count.

    Raises PDFValidationError with a user-friendly message if it is not.
    """
    path = Path(pdf_path)

    if not path.is_file():
        raise PDFValidationError(f"File not found: {path.name}")

    if path.suffix.lower() != ".pdf":
        raise PDFValidationError("Only .pdf files are accepted.")

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise PDFValidationError("The file is empty.")
    if size_bytes > max_size_mb * 1024 * 1024:
        raise PDFValidationError(f"The file is larger than {max_size_mb} MB.")

    with open(path, "rb") as f:
        if f.read(len(PDF_MAGIC_BYTES)) != PDF_MAGIC_BYTES:
            raise PDFValidationError("The file does not look like a real PDF.")

    try:
        with pymupdf.open(path) as doc:
            if doc.needs_pass:
                raise PDFValidationError("The PDF is password-protected.")
            if doc.page_count == 0:
                raise PDFValidationError("The PDF has no pages.")
            return doc.page_count
    except PDFValidationError:
        raise
    except Exception as exc:
        raise PDFValidationError(f"The PDF is corrupted or unreadable: {exc}") from exc