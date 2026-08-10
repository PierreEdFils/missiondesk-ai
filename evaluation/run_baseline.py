"""Run one retrieval backend plus routing/language/escalation compatibility metrics."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.retrieval_benchmark import (  # noqa: E402
    evaluate_non_retrieval,
    evaluate_repository,
    load_gold,
    validate_gold,
)
from missiondesk.config import Settings  # noqa: E402
from missiondesk.service import MissionDeskService  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("bm25", "vector", "hybrid"),
        help="Override RETRIEVAL_BACKEND for this evaluation run.",
    )
    args = parser.parse_args()
    gold_path = PROJECT_ROOT / "evaluation" / "gold_questions.jsonl"
    corpus_path = PROJECT_ROOT / "data" / "processed" / "knowledge_chunks.json"
    rows = load_gold(gold_path)
    validate_gold(rows, json.loads(corpus_path.read_text(encoding="utf-8")))
    settings = Settings.from_env()
    if args.backend:
        settings = replace(settings, retrieval_backend=args.backend)
    service = MissionDeskService(settings=replace(settings, top_k=5))
    try:
        retrieval = evaluate_repository(service.repository, rows)
    finally:
        service.close()
    other = evaluate_non_retrieval(rows)
    overall = retrieval["overall"]
    print(f"Backend: {settings.retrieval_backend}")
    print(f"Questions: {overall['count']}")
    print(f"Retrieval Hit Rate@1: {overall['hit_at_1']:.1%}")
    print(f"Retrieval Hit Rate@3: {overall['hit_at_3']:.1%}")
    print(f"Retrieval Hit Rate@5: {overall['hit_at_5']:.1%}")
    print(f"Retrieval MRR: {overall['mrr']:.3f}")
    print(f"Language accuracy: {other['language_accuracy']:.1%}")
    print(f"Routing accuracy: {other['routing_accuracy']:.1%}")
    print(f"Escalation accuracy: {other['escalation_accuracy']:.1%}")


if __name__ == "__main__":
    main()
