"""Vietnamese text normalisation and tokenisation."""

import re
import unicodedata
from itertools import pairwise

_INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u202a-\u202e\u2060\ufeff\ufffe]")
_SPACES = re.compile(r"[^\S\n]+")
_WORD = re.compile(r"[^\W_]+(?:[.,/-][^\W_]+)*")
_SENTENCE_END = re.compile(r"(?<=[.!?;…])\s+")


def clean_text(text: str) -> str:
    """Normalise to NFC, drop invisible characters and collapse whitespace.

    Vietnamese letters can be stored composed ("ế") or decomposed ("e" + two marks). They look
    the same but do not match each other, so both documents and queries must go through here.
    """
    text = unicodedata.normalize("NFC", text)
    text = _INVISIBLE.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(_SPACES.sub(" ", line).strip() for line in text.split("\n")).strip()


def tokenize(text: str) -> list[str]:
    """Lower-cased syllables plus adjacent pairs, for BM25.

    Whitespace separates syllables in Vietnamese, not words: "lao động" is one word. Adding
    bigrams lets BM25 match such compounds without a word-segmentation dependency.
    """
    syllables = _WORD.findall(clean_text(text).lower())
    return syllables + [f"{a}_{b}" for a, b in pairwise(syllables)]


def split_sentences(text: str) -> list[str]:
    """Split after sentence punctuation, unless the next word is lower-case ("TP. hcm")."""
    sentences: list[str] = []
    for part in _SENTENCE_END.split(text):
        if sentences and part[:1].islower():
            sentences[-1] = f"{sentences[-1]} {part}"
        elif part:
            sentences.append(part)
    return sentences


def count_words(text: str) -> int:
    return len(text.split())
