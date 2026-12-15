"""Load one or many PDFs: validate, detect duplicates, extract pages."""

from dataclasses import dataclass, field
from pathlib import Path

from app.ingestion.pdf_loader import PageText, extract_pages
from app.ingestion.registry import DocumentRegistry
from app.ingestion.validation import (
    PDFValidationError,
    compute_file_hash,
    validate_pdf,
)


@dataclass
class LoadResult:
    """The outcome of trying to load one file."""

    filename: str
    status: str  # "loaded", "duplicate" or "failed"
    message: str
    doc_id: str | None = None
    pages: list[PageText] = field(default_factory=list)


def load_pdf(pdf_path: str | Path, registry: DocumentRegistry) -> LoadResult:
    """Validate one PDF, skip it if already known, otherwise extract its pages."""
    path = Path(pdf_path)

    try:
        page_count = validate_pdf(path)
    except PDFValidationError as exc:
        return LoadResult(path.name, "failed", str(exc))

    file_hash = compute_file_hash(path)
    existing = registry.get(file_hash)
    if existing:
        return LoadResult(
            path.name,
            "duplicate",
            f"Already uploaded as '{existing['filename']}'.",
            doc_id=existing["doc_id"],
        )

    doc_id = file_hash[:12]
    try:
        pages = extract_pages(path, doc_id)
    except Exception as exc:
        return LoadResult(path.name, "failed", f"Text extraction failed: {exc}")

    if not any(page.text for page in pages):
        return LoadResult(
            path.name,
            "failed",
            "No extractable text found. The PDF may be a scanned image (OCR is not supported).",
        )

    registry.add(file_hash, doc_id, path.name, page_count)
    return LoadResult(
        path.name, "loaded", f"Loaded {page_count} pages.", doc_id=doc_id, pages=pages
    )


def load_pdfs(pdf_paths: list[str | Path], registry: DocumentRegistry) -> list[LoadResult]:
    """Load several PDFs. One bad file never stops the others."""
    return [load_pdf(path, registry) for path in pdf_paths]