"""Shared pieces of the evaluation: dataset, gold matching and metrics."""

import json
import math
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from vnrag.models import Chunk
from vnrag.text import clean_text

EVAL_DIR = Path(__file__).parent


class Gold(BaseModel):
    file: str
    quote: str


class Question(BaseModel):
    id: str
    question: str
    answerable: bool
    reference_answer: str | None
    gold: list[Gold]


def load_questions(name: str) -> list[Question]:
    lines = (EVAL_DIR / name).read_text(encoding="utf-8").splitlines()
    return [Question.model_validate_json(line) for line in lines if line.strip()]


def _flat(text: str) -> str:
    return " ".join(clean_text(text).split()).casefold()


def is_gold(chunk: Chunk, question: Question) -> bool:
    """A chunk is gold when it contains one of the evidence quotes verbatim.

    Storing quotes instead of chunk ids keeps the eval set valid when chunking changes.
    """
    text = _flat(chunk.text)
    return any(gold.file == chunk.file and _flat(gold.quote) in text for gold in question.gold)


def missing_gold(questions: list[Question], chunks: list[Chunk]) -> list[str]:
    """Quotes that no indexed chunk contains: a wrong quote or one split across two chunks."""
    texts = [(chunk.file, _flat(chunk.text)) for chunk in chunks]
    return [
        f"{question.id}: {gold.quote}"
        for question in questions
        for gold in question.gold
        if not any(file == gold.file and _flat(gold.quote) in text for file, text in texts)
    ]


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation between closest ranks (same as numpy's default)."""
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def first_gold_rank(flags: list[bool]) -> int | None:
    return next((rank for rank, gold in enumerate(flags, start=1) if gold), None)


def write_jsonl[T: BaseModel](path: Path, rows: list[T]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8")


def read_jsonl[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    if not path.exists():
        return []
    adapter = TypeAdapter(model)
    return [
        adapter.validate_python(json.loads(line)) for line in path.read_text("utf-8").splitlines()
    ]
