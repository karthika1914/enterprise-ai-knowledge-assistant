"""Extract text from PDF files, one record per page, keeping page numbers."""

from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass
class PageText:
    """The text of one PDF page, plus where it came from."""

    doc_id: str
    filename: str
    page_number: int  # 1-based, the way a person would read it
    text: str


def extract_pages(pdf_path: str | Path, doc_id: str) -> list[PageText]:
    """Read a PDF and return one PageText per page."""
    path = Path(pdf_path)
    pages: list[PageText] = []

    with pymupdf.open(path) as doc:
        for index, page in enumerate(doc):
            text = page.get_text().strip()
            pages.append(
                PageText(
                    doc_id=doc_id,
                    filename=path.name,
                    page_number=index + 1,
                    text=text,
                )
            )

    return pages