"""Section-aware chunking with overlap."""

import uuid
from itertools import groupby

from vnrag.models import Block, Chunk
from vnrag.text import count_words, split_sentences

_NAMESPACE = uuid.UUID("6f0c1a52-6f0e-4b43-9d3c-6b1f0b8a2f11")


def _split_long(block: Block, max_words: int) -> list[Block]:
    """Split a block into sentences, and any sentence still too long into word windows."""
    if count_words(block.text) <= max_words:
        return [block]
    parts: list[str] = []
    for sentence in split_sentences(block.text):
        words = sentence.split()
        parts.extend(" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words))
    return [block.model_copy(update={"text": part}) for part in parts]


def _overlap_tail(units: list[Block], overlap_words: int) -> list[Block]:
    """Trailing context repeated in the next chunk: whole units, else the last words of one."""
    tail: list[Block] = []
    total = 0
    for unit in reversed(units):
        words = count_words(unit.text)
        if total + words > overlap_words:
            break
        tail.insert(0, unit)
        total += words
    if not tail and units and overlap_words > 0:
        last = units[-1]
        text = "…" + " ".join(last.text.split()[-overlap_words:])
        tail = [last.model_copy(update={"text": text})]
    return tail


def chunk_blocks(
    blocks: list[Block], *, file: str, title: str, max_words: int, overlap_words: int
) -> list[Chunk]:
    """Pack paragraphs into chunks of at most `max_words`, never mixing two sections.

    Consecutive chunks of the same section share up to `overlap_words`.
    """
    if not 0 <= overlap_words < max_words // 2:
        raise ValueError("overlap_words must be >= 0 and below half of max_words")
    chunks: list[Chunk] = []

    def emit(units: list[Block], section: str) -> None:
        text = "\n".join(unit.text for unit in units)
        pages = [unit.page for unit in units if unit.page is not None]
        index = len(chunks)
        chunks.append(
            Chunk(
                id=str(uuid.uuid5(_NAMESPACE, f"{file}\x00{index}\x00{text}")),
                file=file,
                title=title,
                section=section,
                page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None,
                index=index,
                text=text,
            )
        )

    for section, group in groupby(blocks, key=lambda block: block.section):
        units = [part for block in group for part in _split_long(block, max_words - overlap_words)]
        current: list[Block] = []
        size = 0
        for unit in units:
            words = count_words(unit.text)
            if current and size + words > max_words:
                emit(current, section)
                current = _overlap_tail(current, overlap_words)
                size = sum(count_words(u.text) for u in current)
            current.append(unit)
            size += words
        if current:
            emit(current, section)
    return chunks
