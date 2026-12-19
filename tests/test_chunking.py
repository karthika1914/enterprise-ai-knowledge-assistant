from app.ingestion.chunking import chunk_pages
from app.ingestion.pdf_loader import PageText

def make_page(text, page_number=1):
    return PageText(doc_id="doc1", filename="f.pdf", page_number=page_number, text=text)