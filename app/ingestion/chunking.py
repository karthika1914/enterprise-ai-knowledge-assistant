"""Split cleaned pages into overlapping chunks that each keep their source page."""

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.pdf_loader import PageText

CHUNK_SIZE = 600  # characters, roughly 150 tokens for plain prose, more for math-heavy text
CHUNK_OVERLAP = 90
MIN_CHUNK_CHARS = 40  # skip fragments too short to be useful, like a lone "3.1"


@dataclass
class Chunk:
    """A searchable piece of text, with everything needed to cite it."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int  # position within its page, starting at 0
    text: str


def chunk_pages(
    pages: list[PageText],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split each page into overlapping chunks. A chunk never spans two pages."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: list[Chunk] = []
    for page in pages:
        if not page.text.strip():
            continue

        index = 0
        for piece in splitter.split_text(page.text):
            text = " ".join(piece.split())  # turn line breaks into single spaces
            if len(text) < MIN_CHUNK_CHARS:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{page.doc_id}-p{page.page_number}-c{index}",
                    doc_id=page.doc_id,
                    filename=page.filename,
                    page_number=page.page_number,
                    chunk_index=index,
                    text=text,
                )
            )
            index += 1

    return chunks