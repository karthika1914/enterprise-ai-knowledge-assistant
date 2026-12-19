"""Clean extracted page text: remove repeated headers/footers and fix hyphenation."""

import re
from collections import Counter
from dataclasses import replace

from app.ingestion.pdf_loader import PageText

EDGE_LINES = 3  # how many lines at the top and bottom of a page we inspect
MIN_PAGES_FOR_DETECTION = 4  # too few pages to tell what "repeats"
REPEAT_THRESHOLD = 0.5  # a line must appear on at least half the pages

_HYPHEN_BREAK = re.compile(r"([A-Za-z])-\n([a-z])")


def _normalise(line: str) -> str:
    """Lowercase a line and replace every number with '#', so page numbers match."""
    return re.sub(r"\d+", "#", line.strip().lower())


def _edge_positions(num_lines: int) -> set[int]:
    """Positions of the first and last few lines of a page."""
    top = range(min(EDGE_LINES, num_lines))
    bottom = range(max(0, num_lines - EDGE_LINES), num_lines)
    return set(top) | set(bottom)


def find_repeated_lines(pages: list[PageText]) -> set[str]:
    """Find header/footer lines that repeat across many pages."""
    if len(pages) < MIN_PAGES_FOR_DETECTION:
        return set()

    counts: Counter[str] = Counter()
    for page in pages:
        lines = [line for line in page.text.splitlines() if line.strip()]
        edge_lines = {_normalise(lines[i]) for i in _edge_positions(len(lines))}
        counts.update(edge_lines)  # each line counted once per page

    needed = len(pages) * REPEAT_THRESHOLD
    return {line for line, count in counts.items() if count >= needed}


def remove_repeated_lines(text: str, repeated: set[str]) -> str:
    """Remove repeated header/footer lines, but only from the page edges."""
    lines = text.splitlines()
    non_empty = [i for i, line in enumerate(lines) if line.strip()]
    edge_indexes = {non_empty[i] for i in _edge_positions(len(non_empty))}

    kept = [
        line
        for i, line in enumerate(lines)
        if not (i in edge_indexes and _normalise(line) in repeated)
    ]
    return "\n".join(kept).strip()


def fix_hyphenation(text: str) -> str:
    """Join words split by a hyphen at the end of a line: 'prob-\\nlems' -> 'problems'."""
    return _HYPHEN_BREAK.sub(r"\1\2", text)


def clean_pages(pages: list[PageText]) -> list[PageText]:
    """Return cleaned copies of the pages. Page numbers are never changed."""
    repeated = find_repeated_lines(pages)
    cleaned = []
    for page in pages:
        text = remove_repeated_lines(page.text, repeated)
        text = fix_hyphenation(text)
        cleaned.append(replace(page, text=text))
    return cleaned