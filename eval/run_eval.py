"""Evaluate dense-only, hybrid and hybrid + rerank, and write eval/results.md.

Stages, each saved to eval/runs/ so that every number in the report can be traced:
  retrieve  rank of the first gold chunk in the top 10
  answer    end-to-end /ask pipeline: answer, citations, latency
  judge     answer correctness, scored by a second LLM with eval/rubric.md
  report    aggregate the saved files into eval/results.md and README.md (calls no model)

`answer` and `judge` resume from their saved rows, except rows whose question or answer text has
changed since. Pass --fresh to start again, for example after changing a model or a prompt.
"""

import argparse
import json
import platform
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from common import (
    EVAL_DIR,
    Question,
    first_gold_rank,
    is_gold,
    load_questions,
    mean,
    missing_gold,
    percentile,
    read_jsonl,
    write_jsonl,
)
from vnrag.config import Settings, get_settings
from vnrag.llm.clients import LLMClient, LLMError, build_llm
from vnrag.models import RetrievalMode
from vnrag.pipeline import RagPipeline, build_pipeline
from vnrag.retrieval.encoders import resolve_dtype

RUNS = EVAL_DIR / "runs"
RUBRIC = EVAL_DIR / "rubric.md"
INFO = RUNS / "info.json"
CASES = RUNS / "judge_cases.jsonl"
RESULTS = EVAL_DIR / "results.md"
REVIEW = EVAL_DIR / "review.jsonl"
README = EVAL_DIR.parent / "README.md"
README_BLOCK = re.compile(r"(<!-- eval:start -->\n).*?(<!-- eval:end -->)", re.DOTALL)
JUDGE_MODEL = "qwen2.5:14b"
CITATION = re.compile(r"\s*\[[^\[\]]*\]")
RANK_DEPTH = 10
RECALL_AT = 5
STAGES = ("retrieve", "answer", "judge", "report")
LABELS = {
    RetrievalMode.DENSE: "Dense only",
    RetrievalMode.HYBRID: "Hybrid (dense + BM25, RRF)",
    RetrievalMode.HYBRID_RERANK: "Hybrid + rerank",
}


class RankRow(BaseModel):
    id: str
    first_gold_rank: int | None
    confidence: float


class AnswerRow(BaseModel):
    id: str
    question: str
    answer: str
    refused: bool
    refusal_reason: str | None
    cited: list[str]
    cited_gold: list[bool]
    gold_in_context: bool
    search_ms: float
    rerank_ms: float
    generate_ms: float
    total_ms: float


class JudgeRow(BaseModel):
    id: str
    answer: str  # the exact text that was scored
    score: int
    reason: str


class ReviewRow(BaseModel):
    """A second score for the judge's answer, made by reading it before seeing the verdicts."""

    mode: RetrievalMode
    id: str
    answer: str
    score: int


class CaseRow(BaseModel):
    """The judge's score for one of eval/judge_cases.jsonl, written by check_judge.py."""

    id: str
    expected: int
    score: int
    reason: str


class RunInfo(BaseModel):
    date: str
    cpu: str
    embedding_model: str
    reranker_model: str
    dtype: str
    generator: str
    judge: str
    chunks: int
    chunk_words: int
    chunk_overlap_words: int
    candidate_k: int
    top_k: int
    min_rerank_score: float
    min_dense_score: float


def path_for(stage: str, mode: RetrievalMode) -> Path:
    return RUNS / f"{stage}_{mode}.jsonl"


def cpu_name() -> str:
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        return platform.processor() or platform.machine()
    match = re.search(r"model name\s*:\s*(.+)", text)
    return f"{match.group(1) if match else platform.machine()}, {text.count('processor	:')} vCPU"


def run_retrieve(pipeline: RagPipeline, questions: list[Question]) -> None:
    for mode in RetrievalMode:
        rows = []
        for question in questions:
            result = pipeline.retrieve(question.question, mode, RANK_DEPTH)
            flags = [is_gold(item.chunk, question) for item in result.chunks]
            rows.append(
                RankRow(
                    id=question.id,
                    first_gold_rank=first_gold_rank(flags),
                    confidence=result.confidence,
                )
            )
        write_jsonl(path_for("retrieve", mode), rows)
        print(f"retrieve {mode}: {len(rows)} questions", flush=True)


def run_answer(pipeline: RagPipeline, questions: list[Question]) -> None:
    # Load both models first so that no measured request pays for a cold start.
    pipeline.ask("Người lao động có những quyền gì?", RetrievalMode.HYBRID_RERANK)
    texts = {question.id: question.question for question in questions}
    rows = {
        mode: {
            row.id: row
            for row in read_jsonl(path_for("answer", mode), AnswerRow)
            if texts.get(row.id) == row.question
        }
        for mode in RetrievalMode
    }
    # Interleave the modes so that machine drift affects all of them equally, a third of the set
    # apart so that the LLM server cannot reuse its prompt cache for the same question.
    offset = len(questions) // len(RetrievalMode)
    for step in range(len(questions)):
        for lane, mode in enumerate(RetrievalMode):
            question = questions[(step + lane * offset) % len(questions)]
            if question.id in rows[mode]:
                continue
            row = answer_one(pipeline, question, mode)
            rows[mode][question.id] = row
            ordered = [rows[mode][q.id] for q in questions if q.id in rows[mode]]
            write_jsonl(path_for("answer", mode), ordered)
            print(f"answer {mode} {question.id}: {row.total_ms / 1000:.1f}s", flush=True)


def answer_one(pipeline: RagPipeline, question: Question, mode: RetrievalMode) -> AnswerRow:
    result = pipeline.ask(question.question, mode)
    by_id = {item.chunk.id: item.chunk for item in result.retrieved_chunks}
    return AnswerRow(
        id=question.id,
        question=question.question,
        answer=result.answer,
        refused=result.refused,
        refusal_reason=result.refusal_reason,
        cited=[citation.label for citation in result.citations],
        cited_gold=[is_gold(by_id[c.chunk_id], question) for c in result.citations],
        gold_in_context=any(is_gold(chunk, question) for chunk in by_id.values()),
        **result.latency.model_dump(),
    )


def judge_prompt(rubric: Path = RUBRIC) -> str:
    return rubric.read_text(encoding="utf-8").split("\n---\n", 1)[1].strip()


def judge_one(judge: LLMClient, question: Question, answer: str, prompt: str) -> JudgeRow:
    user = (
        f"CÂU HỎI: {question.question}\n\nĐÁP ÁN THAM CHIẾU: {question.reference_answer}\n\n"
        f"CÂU TRẢ LỜI: {CITATION.sub('', answer).strip()}"
    )
    raw = judge.complete(prompt, user, json_mode=True)
    try:
        data = json.loads(raw)
        score = int(data["score"])
    except (ValueError, KeyError, TypeError) as exc:
        raise LLMError(f"judge returned an unusable verdict for {question.id}: {raw}") from exc
    if score not in (0, 1, 2):
        raise LLMError(f"judge returned score {score} for {question.id}")
    return JudgeRow(id=question.id, answer=answer, score=score, reason=str(data.get("reason", "")))


def run_judge(judge: LLMClient, questions: list[Question]) -> None:
    prompt = judge_prompt()
    for mode in RetrievalMode:
        path = path_for("judge", mode)
        answers = {row.id: row for row in read_jsonl(path_for("answer", mode), AnswerRow)}
        rows = [
            row
            for row in read_jsonl(path, JudgeRow)
            if row.id in answers and answers[row.id].answer == row.answer
        ]
        done = {row.id for row in rows}
        for question in questions:
            if not question.answerable or question.id in done:
                continue
            answer = answers[question.id]
            rows.append(
                JudgeRow(
                    id=question.id,
                    answer=answer.answer,
                    score=0,
                    reason="refused an answerable question",
                )
                if answer.refused
                else judge_one(judge, question, answer.answer, prompt)
            )
            write_jsonl(path, rows)
        print(f"judge {mode}: {len(rows)} answers", flush=True)


def percent(hits: int, total: int) -> str:
    return f"{100 * hits / total:.1f}% ({hits}/{total})" if total else "n/a"


def summarise(mode: RetrievalMode, questions: list[Question]) -> dict[str, str]:
    answerable = {q.id for q in questions if q.answerable}
    ranks = [r for r in read_jsonl(path_for("retrieve", mode), RankRow) if r.id in answerable]
    answers = read_jsonl(path_for("answer", mode), AnswerRow)
    judged = read_jsonl(path_for("judge", mode), JudgeRow)
    if (
        len(ranks) != len(answerable)
        or len(judged) != len(answerable)
        or len(answers) != len(questions)
    ):
        raise SystemExit(f"{mode}: saved runs are incomplete, run the earlier stages first")
    found = [r.first_gold_rank for r in ranks]
    positive = [a for a in answers if a.id in answerable]
    negative = [a for a in answers if a.id not in answerable]
    answered = [a for a in positive if not a.refused]
    citations = [gold for a in answered for gold in a.cited_gold]
    # Refusals that skip the LLM take about two seconds and would flatter the percentiles.
    generated = [a for a in answers if a.refusal_reason != "weak_retrieval"]
    totals = [a.total_ms / 1000 for a in generated]
    retrieval = [(a.search_ms + a.rerank_ms) / 1000 for a in answers]
    return {
        "Recall@5": percent(sum(r is not None and r <= RECALL_AT for r in found), len(found)),
        "MRR@10": f"{mean([1 / r if r else 0.0 for r in found]):.3f}",
        "Answer correctness (judge, mean of 0-2 scaled to 100%)": (
            f"{100 * mean([j.score / 2 for j in judged]):.1f}%"
        ),
        "Fully correct answers (score 2)": percent(sum(j.score == 2 for j in judged), len(judged)),
        "Citation accuracy (answers citing a gold passage)": percent(
            sum(any(a.cited_gold) for a in answered), len(answered)
        ),
        "Citation precision (citations that are gold)": percent(sum(citations), len(citations)),
        "Correct refusals (unanswerable)": percent(sum(a.refused for a in negative), len(negative)),
        "Wrong refusals (answerable)": percent(sum(a.refused for a in positive), len(positive)),
        "Retrieval latency p50 / p95": (
            f"{percentile(retrieval, 0.5):.2f} s / {percentile(retrieval, 0.95):.2f} s"
        ),
        "End-to-end latency p50 / p95": (
            f"{percentile(totals, 0.5):.1f} s / {percentile(totals, 0.95):.1f} s"
        ),
    }


def judge_check() -> list[str]:
    """Compare the judge with eval/review.jsonl. Refusals are excluded: no model scores them."""
    judged = {
        (mode, row.id): row
        for mode in RetrievalMode
        for row in read_jsonl(path_for("judge", mode), JudgeRow)
    }
    refused = {
        (mode, row.id)
        for mode in RetrievalMode
        for row in read_jsonl(path_for("answer", mode), AnswerRow)
        if row.refused
    }
    pairs = [
        (review, judged[review.mode, review.id])
        for review in read_jsonl(REVIEW, ReviewRow)
        if (review.mode, review.id) not in refused
        and judged[review.mode, review.id].answer == review.answer
    ]
    differ = [(review, verdict) for review, verdict in pairs if review.score != verdict.score]
    cases = read_jsonl(CASES, CaseRow)
    return [
        "## Judge check",
        "",
        "On `eval/judge_cases.jsonl`, answers with known scores, the judge gave the expected score "
        f"in {percent(sum(c.score == c.expected for c in cases), len(cases))} of cases.",
        "",
        "The judge's scores against `eval/review.jsonl`, a second pass over the same answers made "
        "without seeing the verdicts. That pass was done by an AI assistant, not by a person.",
        "",
        f"Same score: {percent(len(pairs) - len(differ), len(pairs))}. "
        f"Judge higher: {sum(v.score > r.score for r, v in differ)}. "
        f"Judge lower: {sum(v.score < r.score for r, v in differ)}.",
        "",
        "Fully correct answers according to that pass, with refusals counted as wrong: "
        + ", ".join(
            f"{LABELS[mode]} {percent(scores.count(2), len(scores))}"
            for mode in RetrievalMode
            if (scores := [r.score for r in read_jsonl(REVIEW, ReviewRow) if r.mode == mode])
        )
        + ".",
        "",
        "| Mode | Question | Judge | Review | Judge's reason |",
        "|---|---|---:|---:|---|",
        *(
            f"| {r.mode} | {r.id} | {v.score} | {r.score} | {table_cell(v.reason)} |"
            for r, v in differ
        ),
        "",
    ]


def table_cell(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ")


def render_report(questions: list[Question]) -> tuple[str, str]:
    """Return the full results page and the summary block shown in the README."""
    info = RunInfo.model_validate_json(INFO.read_text(encoding="utf-8"))
    columns = {mode: summarise(mode, questions) for mode in RetrievalMode}
    metrics = list(next(iter(columns.values())))
    answerable = sum(q.answerable for q in questions)
    table = [
        "| Metric | " + " | ".join(LABELS[mode] for mode in columns) + " |",
        "|---|" + "---:|" * len(columns),
        *(
            f"| {m} | " + " | ".join(column[m] for column in columns.values()) + " |"
            for m in metrics
        ),
    ]
    scope = (
        f"{answerable} answerable and {len(questions) - answerable} unanswerable questions over "
        f"{info.chunks} chunks. Generator `{info.generator}`, judge `{info.judge}`, on CPU only "
        f"({info.cpu}), {info.date}."
    )
    lines = [
        "# Evaluation results",
        "",
        "Generated by `eval/run_eval.py`. Do not edit by hand.",
        "",
        scope,
        "",
        *table,
        "",
        "End-to-end latency covers requests that reached the LLM; refusals made before generation "
        "are excluded because they would lower the percentiles.",
        "",
        "## Setup",
        "",
        "| Setting | Value |",
        "|---|---|",
        *(f"| {key.replace('_', ' ')} | {value} |" for key, value in info.model_dump().items()),
        "",
        *judge_check(),
        "## Questions that did not score 2",
        "",
        "| Mode | Question | Score | Gold in top 5 | Judge's reason |",
        "|---|---|---:|---|---|",
    ]
    for mode in columns:
        answers = {a.id: a for a in read_jsonl(path_for("answer", mode), AnswerRow)}
        for row in read_jsonl(path_for("judge", mode), JudgeRow):
            if row.score < 2:
                answer = answers[row.id]
                reason = table_cell(row.reason)
                context = "yes" if answer.gold_in_context else "no"
                lines.append(
                    f"| {mode} | {row.id}: {answer.question} | {row.score} | {context} | {reason} |"
                )
    return "\n".join(lines) + "\n", "\n".join([scope, "", *table]) + "\n"


def run_report(questions: list[Question]) -> None:
    results, summary = render_report(questions)
    RESULTS.write_text(results, encoding="utf-8")
    readme = README.read_text(encoding="utf-8")
    README.write_text(README_BLOCK.sub(rf"\g<1>{summary}\g<2>", readme), encoding="utf-8")
    print(f"{summary}\nwrote {RESULTS} and the table in {README}")


def write_info(settings: Settings, pipeline: RagPipeline, judge: LLMClient) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    info = RunInfo(
        date=datetime.now(UTC).date().isoformat(),
        cpu=cpu_name(),
        dtype=resolve_dtype(settings.model_dtype),
        generator=pipeline.llm.name,
        judge=judge.name,
        chunks=pipeline.store.count(),
        **{
            name: getattr(settings, name)
            for name in RunInfo.model_fields
            if name in Settings.model_fields
        },
    )
    save_info(info)


def save_info(info: RunInfo) -> None:
    INFO.write_text(info.model_dump_json(indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--judge-model", default=JUDGE_MODEL, help="Ollama model used as judge")
    parser.add_argument("--fresh", action="store_true", help="discard saved rows of these stages")
    args = parser.parse_args()

    questions = load_questions("questions.jsonl")
    if args.fresh:
        for stage in args.stages:
            for mode in RetrievalMode:
                path_for(stage, mode).unlink(missing_ok=True)

    settings = get_settings()
    judge = build_llm(settings, ollama_model=args.judge_model)
    if {"retrieve", "answer"} & set(args.stages):
        pipeline = build_pipeline(settings)
        if missing := missing_gold(questions, pipeline.store.all_chunks()):
            print("gold quotes not found in the index:", *missing, sep="\n  ", file=sys.stderr)
            return 1
        write_info(settings, pipeline, judge)
        if "retrieve" in args.stages:
            run_retrieve(pipeline, questions)
        if "answer" in args.stages:
            run_answer(pipeline, questions)
    if "judge" in args.stages:
        run_judge(judge, questions)
        info = RunInfo.model_validate_json(INFO.read_text(encoding="utf-8"))
        save_info(info.model_copy(update={"judge": judge.name}))
    if "report" in args.stages:
        run_report(questions)
    return 0


if __name__ == "__main__":
    sys.exit(main())
