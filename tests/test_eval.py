import json
import sys
from pathlib import Path

import pytest

EVAL = Path(__file__).parents[1] / "eval"
sys.path.insert(0, str(EVAL))

import calibrate  # noqa: E402
import common  # noqa: E402
import run_eval  # noqa: E402
from conftest import FakeLLM  # noqa: E402
from vnrag.llm.clients import LLMError  # noqa: E402
from vnrag.models import Chunk  # noqa: E402


def question(**changes):
    base = {
        "id": "q1", "question": "?", "answerable": True, "reference_answer": "Hai",
        "gold": [{"file": "a.pdf", "quote": "Ít nhất 45 ngày"}],
    }  # fmt: skip
    return common.Question.model_validate(base | changes)


def chunk(text, file="a.pdf"):
    return Chunk(id="1", file=file, title="A", index=0, text=text)


def test_dataset_has_the_documented_shape():
    questions = common.load_questions("questions.jsonl")
    answerable = [q for q in questions if q.answerable]
    assert (len(answerable), len(questions)) == (40, 50)
    assert len({q.id for q in questions}) == 50
    assert all(q.gold and q.reference_answer for q in answerable)
    manifest = json.loads((EVAL.parent / "scripts/corpus_manifest.json").read_text("utf-8"))
    assert {g.file for q in answerable for g in q.gold} == {entry["file"] for entry in manifest}


def test_calibration_and_eval_questions_do_not_overlap():
    evaluated = {q.question for q in common.load_questions("questions.jsonl")}
    assert evaluated.isdisjoint(q.question for q in common.load_questions("calibration.jsonl"))


def test_gold_matching_ignores_line_breaks_and_case_but_not_the_file():
    assert common.is_gold(chunk("a) ít nhất\n45 ngày nếu"), question())
    assert not common.is_gold(chunk("Ít nhất 45 ngày", file="b.pdf"), question())
    assert common.missing_gold([question()], [chunk("khác")]) == ["q1: Ít nhất 45 ngày"]


def test_percentile_and_rank():
    assert common.percentile([1, 2, 3, 4], 0.5) == 2.5
    assert common.percentile([5], 0.95) == 5
    assert common.first_gold_rank([False, True, True]) == 2
    assert common.first_gold_rank([False]) is None


def test_threshold_separates_clean_scores_at_the_midpoint():
    assert calibrate.best_threshold([0.8, 0.9], [0.1, 0.2]) == (0.5, 0, 0)


def test_threshold_prefers_a_wrong_pass_over_a_wrong_refusal():
    cut, refused, passed = calibrate.best_threshold([0.3, 0.9], [0.1, 0.4])
    assert (pytest.approx(cut), refused, passed) == (0.2, 0, 1)


def test_judge_reads_the_rubric_and_validates_the_score():
    assert run_eval.judge_prompt().startswith("Bạn là giám khảo")
    llm = FakeLLM('{"reason": "đủ", "score": 2}')
    row = run_eval.judge_one(llm, question(), "Hai [a.pdf, tr. 1].", "rubric")
    assert (row.score, row.reason) == (2, "đủ")
    assert llm.prompts[-1].endswith("CÂU TRẢ LỜI: Hai.")  # the judge never sees citations
    for bad in ("không phải json", '{"score": 5}', "{}"):
        with pytest.raises(LLMError):
            run_eval.judge_one(FakeLLM(bad), question(), "Hai", "rubric")


def test_published_numbers_match_the_saved_runs():
    results, summary = run_eval.render_report(common.load_questions("questions.jsonl"))
    assert run_eval.RESULTS.read_text("utf-8") == results
    assert summary in run_eval.README.read_text("utf-8")
