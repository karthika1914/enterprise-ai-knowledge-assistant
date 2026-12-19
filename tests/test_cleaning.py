"""Tests for text cleaning."""

from app.ingestion.cleaning import fix_hyphenation, remove_repeated_lines


def test_fix_hyphenation_joins_split_word():
    assert fix_hyphenation("prob-\nlems") == "problems"


def test_fix_hyphenation_keeps_normal_hyphens():
    assert fix_hyphenation("state-of-the-art") == "state-of-the-art"


def test_remove_repeated_lines_removes_header_only():
    result = remove_repeated_lines("Header\nBody text here", {"header"})
    assert result == "Body text here"


def test_remove_repeated_lines_ignores_middle_of_page():
    text = "\n".join(["a1", "b2", "c3", "Header", "d4", "e5", "f6", "g7"])
    result = remove_repeated_lines(text, {"header"})
    assert "Header" in result  # only the top and bottom 3 lines are inspected