"""Text normalization for comparing words and scoring transcripts."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

_DASHES = re.compile("[-\u2010\u2011\u2012\u2013\u2014\u2015]")
_NOT_WORD = re.compile(r"[^\w\s]|_")
_SPACES = re.compile(r"\s+")


def word_key(text: str) -> str:
    """Comparison key for one word: case-folded, without punctuation or symbols."""
    folded = unicodedata.normalize("NFC", text).casefold()
    return _NOT_WORD.sub("", folded)


def normalize(text: str) -> str:
    """Normalization for WER and CER: NFC, case-folded, hyphens to spaces, no punctuation or symbols.

    Letters outside ASCII (ą, ę, ł, ż and the rest) are kept.
    """
    folded = unicodedata.normalize("NFC", text).casefold()
    folded = _DASHES.sub(" ", folded)
    folded = _NOT_WORD.sub(" ", folded)
    return _SPACES.sub(" ", folded).strip()


def join_words(words: Iterable[str]) -> str:
    return " ".join(w for w in words if w)


def common_prefix_len(a: list[str], b: list[str]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n
