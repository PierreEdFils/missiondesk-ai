"""Evaluate the deterministic language, routing, retrieval, and escalation baseline."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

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
    dataset_path = PROJECT_ROOT / "evaluation" / "gold_questions.jsonl"
    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    settings = Settings.from_env()
    if args.backend:
        settings = replace(settings, retrieval_backend=args.backend)
    service = MissionDeskService(settings=settings)
    totals = {
        "language": 0,
        "intent": 0,
        "retrieval_hit": 0,
        "escalation": 0,
    }

    try:
        for row in rows:
            response = service.handle(row["question"])
            returned_ids = {citation.id for citation in response.citations}
            expected_ids = set(row["relevant_document_ids"])
            totals["language"] += response.language.value == row["language"]
            totals["intent"] += response.intent.value == row["expected_intent"]
            totals["retrieval_hit"] += bool(returned_ids & expected_ids)
            totals["escalation"] += response.escalation_required == row["should_escalate"]
    finally:
        service.close()

    count = len(rows)
    print(f"Retrieval backend: {settings.retrieval_backend}")
    print(f"Questions: {count}")
    print(f"Language accuracy: {totals['language'] / count:.1%}")
    print(f"Intent accuracy: {totals['intent'] / count:.1%}")
    print(f"Retrieval Hit Rate@{settings.top_k}: {totals['retrieval_hit'] / count:.1%}")
    print(f"Escalation accuracy: {totals['escalation'] / count:.1%}")


if __name__ == "__main__":
    main()
