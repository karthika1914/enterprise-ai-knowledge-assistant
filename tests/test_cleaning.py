"""Tests for text cleaning."""

from app.ingestion.cleaning import (
    fix_hyphenation,
    remove_reference_section,
    remove_repeated_lines,
)
from app.ingestion.pdf_loader import PageText


def make_page(text, page_number):
    return PageText(
        doc_id="d",
        filename="f.pdf",
        page_number=page_number,
        text=text,
    )


def test_fix_hyphenation_joins_split_word():
    assert fix_hyphenation("prob-\nlems") == "problems"


def test_fix_hyphenation_keeps_normal_hyphens():
    assert fix_hyphenation("state-of-the-art") == "state-of-the-art"


def test_remove_repeated_lines_removes_header_only():
    result = remove_repeated_lines(
        "Header\nBody text here",
        {"header"},
    )
    assert result == "Body text here"


def test_remove_repeated_lines_ignores_middle_of_page():
    text = "\n".join(
        ["a1", "b2", "c3", "Header", "d4", "e5", "f6", "g7"]
    )
    result = remove_repeated_lines(text, {"header"})
    assert "Header" in result


def test_references_removed_but_appendix_kept():
    pages = [
        make_page(
            "Conclusion text\nREFERENCES\nAlice A. A paper. 2020.",
            1,
        ),
        make_page(
            "Bob B. Another paper. 2021.\n"
            "A TRAINING DETAILS\nLearning rate 2",
            2,
        ),
    ]

    result = remove_reference_section(pages)

    assert "Conclusion text" in result[0].text
    assert "Alice" not in result[0].text
    assert "Bob" not in result[1].text
    assert "Learning rate" in result[1].text


def test_document_without_references_is_unchanged():
    pages = [
        make_page("Introduction text", 1),
        make_page("Conclusion text", 2),
    ]

    result = remove_reference_section(pages)

    assert [page.text for page in result] == [
        page.text for page in pages
    ]


def test_page_numbers_unchanged_after_reference_removal():
    pages = [
        make_page(
            "Conclusion text\nREFERENCES\nAlice A. Paper.",
            3,
        ),
        make_page("Bob B. Another paper.", 4),
        make_page(
            "C APPENDIX DETAILS\nImportant information.",
            5,
        ),
    ]

    result = remove_reference_section(pages)

    assert [page.page_number for page in result] == [3, 4, 5]