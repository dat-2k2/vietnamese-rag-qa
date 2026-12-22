"""Pick the refusal thresholds on questions that are NOT part of the eval set.

The gate is only the first of two: the LLM can still refuse after a weak passage gets through,
but nothing can recover a question refused here. So a wrong refusal costs twice as much as a
wrong pass, and ties go to the lower threshold. Copy the printed values into config.py / .env.
"""

import sys
from itertools import pairwise

from common import load_questions, missing_gold
from vnrag.config import get_settings
from vnrag.models import RetrievalMode
from vnrag.pipeline import build_pipeline

WRONG_REFUSAL_COST = 2


def best_threshold(positive: list[float], negative: list[float]) -> tuple[float, int, int]:
    """Return the cheapest cut with its numbers of wrong refusals and wrong passes."""
    cuts = [(low + high) / 2 for low, high in pairwise(sorted({*positive, *negative}))]

    def errors(cut: float) -> tuple[int, int]:
        return sum(s < cut for s in positive), sum(s >= cut for s in negative)

    def cost(cut: float) -> int:
        refused, passed = errors(cut)
        return WRONG_REFUSAL_COST * refused + passed

    best = min(cuts, key=lambda cut: (cost(cut), cut))
    return best, *errors(best)


def main() -> int:
    questions = load_questions("calibration.jsonl")
    pipeline = build_pipeline(get_settings())
    if missing := missing_gold(questions, pipeline.store.all_chunks()):
        print("gold quotes not found in the index:", *missing, sep="\n  ")
        return 1
    for mode in (RetrievalMode.DENSE, RetrievalMode.HYBRID_RERANK):
        confidence = {q.id: pipeline.retrieve(q.question, mode).confidence for q in questions}
        positive = sorted(confidence[q.id] for q in questions if q.answerable)
        negative = sorted(confidence[q.id] for q in questions if not q.answerable)
        cut, refused, passed = best_threshold(positive, negative)
        print(f"\n{mode}: threshold {cut:.3f}")
        print(f"  wrong refusals {refused}/{len(positive)}, wrong passes {passed}/{len(negative)}")
        print("  answerable  ", " ".join(f"{s:.3f}" for s in positive))
        print("  unanswerable", " ".join(f"{s:.3f}" for s in negative))
    return 0


if __name__ == "__main__":
    sys.exit(main())
