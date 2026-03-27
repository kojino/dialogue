"""Shared utilities."""

import re


def detect_language(text: str) -> str:
    """Detect if text is Japanese or English. Returns 'ja' or 'en'."""
    cjk_count = sum(
        1 for c in text
        if "\u3040" <= c <= "\u30ff"    # hiragana + katakana
        or "\u4e00" <= c <= "\u9fff"     # CJK unified ideographs
        or "\uff00" <= c <= "\uffef"     # fullwidth forms
    )
    return "ja" if cjk_count > 2 else "en"
