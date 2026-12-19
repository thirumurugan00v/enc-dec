"""Text normalization and word-level segmentation helpers.

NOTE: These helpers perform NO transliteration. They only split user input
into alphabetic chunks vs. whitespace/punctuation so that each word token
can be passed through the trained PyTorch Transformer model.
"""

from __future__ import annotations

import re
import unicodedata

# Matches contiguous ASCII/Latin letters and internal apostrophes/hyphens carefully
_TOKEN_SPLIT_RE = re.compile(r"([A-Za-z]+)|([^A-Za-z]+)")


def nfc_normalize(text: str) -> str:
    """Apply canonical Unicode NFC normalization."""
    return unicodedata.normalize("NFC", text)


def split_transliteration_segments(text: str) -> list[tuple[str, bool]]:
    """Split text into ordered segments: (segment_text, should_transliterate).

    Only Latin alphabetic words have should_transliterate=True; whitespace,
    numbers, punctuation, and already-native script text are preserved as-is.
    """
    segments: list[tuple[str, bool]] = []
    for match in _TOKEN_SPLIT_RE.finditer(text):
        word, other = match.groups()
        if word is not None:
            segments.append((word, True))
        elif other is not None:
            segments.append((other, False))
    return segments


def is_tamil_char(ch: str) -> bool:
    """Return True if the character falls in the Unicode Tamil block (U+0B80..U+0BFF)."""
    code = ord(ch)
    return 0x0B80 <= code <= 0x0BFF


def is_latin_letter(ch: str) -> bool:
    """Return True if the character is an ASCII Latin letter."""
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z")
