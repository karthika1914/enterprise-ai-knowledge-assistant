"""Clean extracted page text: repeated headers/footers, bibliography, and hyphenation."""

import re
from collections import Counter
from dataclasses import replace

from app.ingestion.pdf_loader import PageText

EDGE_LINES = 3
MIN_PAGES_FOR_DETECTION = 4
REPEAT_THRESHOLD = 0.5

_HYPHEN_BREAK = re.compile(r"([A-Za-z])-\n([a-z])")
_REFERENCES_HEADING = re.compile(
    r"^(\d+\.?\s+)?(references|bibliography)$",
    re.IGNORECASE,
)
_APPENDIX_HEADING = re.compile(r"^[A-Z]\s+[A-Z][A-Z ,&:-]{4,}$")


def _normalise(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def _edge_positions(num_lines: int) -> set[int]:
    top = range(min(EDGE_LINES, num_lines))
    bottom = range(max(0, num_lines - EDGE_LINES), num_lines)
    return set(top) | set(bottom)


def find_repeated_lines(pages: list[PageText]) -> set[str]:
    if len(pages) < MIN_PAGES_FOR_DETECTION:
        return set()

    counts: Counter[str] = Counter()

    for page in pages:
        lines = [line for line in page.text.splitlines() if line.strip()]
        edge_lines = {
            _normalise(lines[i])
            for i in _edge_positions(len(lines))
        }
        counts.update(edge_lines)

    needed = len(pages) * REPEAT_THRESHOLD
    return {
        line for line, count in counts.items()
        if count >= needed
    }


def remove_repeated_lines(text: str, repeated: set[str]) -> str:
    lines = text.splitlines()
    non_empty = [i for i, line in enumerate(lines) if line.strip()]
    edge_indexes = {
        non_empty[i]
        for i in _edge_positions(len(non_empty))
    }

    kept = [
        line
        for i, line in enumerate(lines)
        if not (i in edge_indexes and _normalise(line) in repeated)
    ]

    return "\n".join(kept).strip()


def fix_hyphenation(text: str) -> str:
    return _HYPHEN_BREAK.sub(r"\1\2", text)


def remove_reference_section(
    pages: list[PageText],
) -> list[PageText]:
    in_references = False
    result = []

    for page in pages:
        kept = []

        for line in page.text.splitlines():
            stripped = line.strip()

            if (
                not in_references
                and _REFERENCES_HEADING.match(stripped)
            ):
                in_references = True
                continue

            if (
                in_references
                and _APPENDIX_HEADING.match(stripped)
            ):
                in_references = False

            if not in_references:
                kept.append(line)

        result.append(
            replace(page, text="\n".join(kept).strip())
        )

    return result


def clean_pages(
    pages: list[PageText],
    drop_references: bool = True,
) -> list[PageText]:
    repeated = find_repeated_lines(pages)
    cleaned = []

    for page in pages:
        text = remove_repeated_lines(page.text, repeated)
        text = fix_hyphenation(text)
        cleaned.append(replace(page, text=text))

    return (
        remove_reference_section(cleaned)
        if drop_references
        else cleaned
    )