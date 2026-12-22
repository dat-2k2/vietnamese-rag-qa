import pytest

from conftest import FakeLLM
from vnrag.generation import REFUSAL, build_prompt, generate_answer, resolve_citations
from vnrag.models import Chunk, ScoredChunk


@pytest.fixture
def sources():
    return [
        ScoredChunk(
            chunk=Chunk(id=str(i), file=f"f{i}.pdf", title=f"T{i}", index=0, text=f"nội dung {i}", page_start=i, page_end=i),
            score=0.9,
        )
        for i in (1, 2)
    ]  # fmt: skip


def test_markers_become_file_and_page(sources):
    text, citations = resolve_citations("Hai tháng [1]. Ba tháng [1, 2].", sources)
    assert text == "Hai tháng [f1.pdf, tr. 1]. Ba tháng [f1.pdf, tr. 1] [f2.pdf, tr. 2]."
    assert [c.number for c in citations] == [1, 2]


def test_invented_source_numbers_are_dropped(sources):
    text, citations = resolve_citations("Đúng [2], bịa [7].", sources)
    assert text == "Đúng [f2.pdf, tr. 2], bịa."
    assert [c.file for c in citations] == ["f2.pdf"]


def test_verbose_marker_is_understood(sources):
    assert len(resolve_citations("A [Nguồn 1; nguồn 2]", sources)[1]) == 2


def test_prompt_numbers_every_source(sources):
    prompt = build_prompt("Hỏi gì?", sources)
    assert "[1] T1" in prompt and "[2] T2" in prompt and "Hỏi gì?" in prompt


def test_model_refusal_is_normalised(sources):
    result = generate_answer(FakeLLM("Không tìm thấy trong tài liệu."), "?", sources)
    assert (result.refused, result.answer, result.citations) == (True, REFUSAL, [])


def test_uncited_answer_is_retried_once(sources):
    llm = FakeLLM("Hai tháng.", "Hai tháng [1].")
    assert not generate_answer(llm, "?", sources).refused
    assert len(llm.prompts) == 2


def test_answer_that_never_cites_is_refused(sources):
    llm = FakeLLM("Hai tháng.")
    assert generate_answer(llm, "?", sources).answer == REFUSAL
    assert len(llm.prompts) == 2
