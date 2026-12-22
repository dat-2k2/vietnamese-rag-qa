"""Measure a judge model and rubric on answers with known scores (eval/judge_cases.jsonl).

Run it before trusting a new judge or a changed rubric. Results are saved to eval/runs/ and shown in
eval/results.md.
"""

import argparse
import sys
from pathlib import Path

from pydantic import BaseModel

from common import EVAL_DIR, Question, read_jsonl, write_jsonl
from run_eval import CASES, JUDGE_MODEL, CaseRow, judge_one, judge_prompt
from vnrag.config import get_settings
from vnrag.llm.clients import build_llm


class JudgeCase(BaseModel):
    id: str
    question: str
    reference_answer: str
    answer: str
    score: int


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge-model", default=JUDGE_MODEL)
    parser.add_argument("--rubric", type=Path, default=EVAL_DIR / "rubric.md")
    parser.add_argument("--out", type=Path, default=CASES)
    args = parser.parse_args()

    judge = build_llm(get_settings(), ollama_model=args.judge_model)
    prompt = judge_prompt(args.rubric)
    rows = []
    for case in read_jsonl(EVAL_DIR / "judge_cases.jsonl", JudgeCase):
        question = Question(
            id=case.id,
            question=case.question,
            answerable=True,
            reference_answer=case.reference_answer,
            gold=[],
        )
        verdict = judge_one(judge, question, case.answer, prompt)
        rows.append(
            CaseRow(id=case.id, expected=case.score, score=verdict.score, reason=verdict.reason)
        )
        if verdict.score != case.score:
            print(f"{case.id}: expected {case.score}, got {verdict.score}: {verdict.reason}")
    write_jsonl(args.out, rows)
    same = sum(row.score == row.expected for row in rows)
    print(f"{judge.name}, {args.rubric.name}: {same}/{len(rows)} cases scored as expected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
