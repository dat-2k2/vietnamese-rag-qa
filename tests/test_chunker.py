from itertools import pairwise

import pytest

from vnrag.ingest.chunker import chunk_blocks
from vnrag.models import Block
from vnrag.text import count_words


def words(n, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(n))


def chunk(blocks, max_words=50, overlap_words=10):
    return chunk_blocks(
        blocks, file="a.pdf", title="A", max_words=max_words, overlap_words=overlap_words
    )


def test_chunks_never_mix_sections():
    chunks = chunk([Block(text=words(5), section="S1"), Block(text=words(5), section="S2")])
    assert [c.section for c in chunks] == ["S1", "S2"]


def test_chunks_respect_size_and_share_overlap():
    blocks = [Block(text=words(20, f"p{i}_"), page=1, section="S") for i in range(6)]
    chunks = chunk(blocks)
    assert len(chunks) > 1
    assert all(count_words(c.text) <= 50 for c in chunks)
    for left, right in pairwise(chunks):
        assert left.text.split()[-10:] == right.text.replace("…", "").split()[:10]


def test_no_word_is_lost_in_a_very_long_paragraph():
    text = words(333)
    chunks = chunk([Block(text=text, section="S")])
    covered = {w.strip("…") for c in chunks for w in c.text.split()}
    assert set(text.split()) <= covered


def test_page_range_spans_only_the_chunk_content():
    chunks = chunk(
        [Block(text=words(10), page=5, section="S"), Block(text=words(10), page=6, section="S")]
    )
    assert (chunks[0].page_start, chunks[0].page_end) == (5, 6)
    assert chunks[0].citation == "[a.pdf, tr. 5-6]"


def test_page_less_formats_cite_the_section():
    assert chunk([Block(text="x", section="Lịch sử")])[0].citation == "[a.pdf, mục “Lịch sử”]"


def test_ids_are_stable_and_unique():
    blocks = [Block(text=words(200), section="S")]
    first, second = chunk(blocks), chunk(blocks)
    assert [c.id for c in first] == [c.id for c in second]
    assert len({c.id for c in first}) == len(first)


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError, match="overlap"):
        chunk([Block(text="x")], max_words=50, overlap_words=30)
