"""Text normalization used for exact-quote matching (rule 17, decision D-006).

PDF extraction produces line breaks inside sentences, ligatures, curly quotes and soft
hyphens. A literal substring check would reject quotes that are really in the source, so
both the quote and the chunk text go through the same normalization first. The match is
still exact on the normalized text; there is no fuzzy matching.
"""

from __future__ import annotations

import re
import unicodedata

_QUOTES = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "–": "-",
        "—": "-",
        "−": "-",
    }
)
_SOFT_HYPHEN = "­"
# A word broken across lines with a hyphen: "fil-\nter" -> "filter".
_LINE_BREAK_HYPHEN = re.compile(r"(\w)-\s*\n\s*(\w)")
_WHITESPACE = re.compile(r"\s+")


def normalize_for_match(text: str) -> str:
    """Normalize text so that equal content compares equal across extraction quirks."""
    text = unicodedata.normalize("NFKC", text)  # also expands ligatures such as "fi"
    text = text.replace(_SOFT_HYPHEN, "")
    text = text.translate(_QUOTES)
    text = _LINE_BREAK_HYPHEN.sub(r"\1\2", text)
    text = _WHITESPACE.sub(" ", text)
    return text.strip().casefold()


def quote_in_text(quote: str, text: str) -> bool:
    """True if the normalized quote is an exact substring of the normalized text."""
    needle = normalize_for_match(quote)
    return bool(needle) and needle in normalize_for_match(text)


_DOCUMENT_TAG = re.compile(r"<(/?)document", re.IGNORECASE)


def escape_document_tags(text: str) -> str:
    """Tag-like text from a file, escaped so it can never close the <document> block it is
    sent in or open a fake one (rule 19)."""
    return _DOCUMENT_TAG.sub(r"&lt;\1document", text)
