"""Gold-set validation and deterministic retrieval metrics."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

from missiondesk.language import detect_language
from missiondesk.models import Intent, Language
from missiondesk.routing import route_inquiry


REQUIRED_FIELDS = {
    "id",
    "question",
    "language",
    "expected_intent",
    "relevant_document_ids",
    "should_escalate",
    "answerable",
    "tags",
}
METRIC_CUTOFFS = (1, 3, 5)


def load_gold(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def dataset_sha256(path: Path) -> str:
    # Git may check text out with CRLF on Windows. Hash canonical LF bytes so the
    # frozen dataset identity is stable across operating systems.
    canonical = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(canonical).hexdigest()


def validate_gold(
    rows: list[dict[str, object]], corpus: list[dict[str, object]]
) -> None:
    if not rows:
        raise ValueError("The gold set cannot be empty.")
    corpus_by_id = {str(item["document_id"]): item for item in corpus}
    seen_ids: set[str] = set()
    for index, row in enumerate(rows, start=1):
        missing = REQUIRED_FIELDS - row.keys()
        if missing:
            raise ValueError(f"Gold row {index} is missing fields: {sorted(missing)}")
        case_id = row["id"]
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"Gold row {index} has an invalid id.")
        if case_id in seen_ids:
            raise ValueError(f"Duplicate gold id: {case_id}")
        seen_ids.add(case_id)
        if not isinstance(row["question"], str) or len(row["question"].strip()) < 3:
            raise ValueError(f"Gold row {case_id} has an invalid question.")
        try:
            language = Language(str(row["language"]))
            intent = Intent(str(row["expected_intent"]))
        except ValueError as exc:
            raise ValueError(f"Gold row {case_id} has an invalid language or route.") from exc
        relevant_ids = row["relevant_document_ids"]
        if not isinstance(relevant_ids, list) or not relevant_ids:
            raise ValueError(f"Gold row {case_id} needs relevant_document_ids.")
        if len(relevant_ids) != len(set(relevant_ids)):
            raise ValueError(f"Gold row {case_id} has duplicate relevant IDs.")
        for document_id in relevant_ids:
            if document_id not in corpus_by_id:
                raise ValueError(f"Gold row {case_id} references unknown ID {document_id}.")
            document = corpus_by_id[document_id]
            if document["language"] != language.value:
                raise ValueError(f"Gold row {case_id} references a different-language document.")
            if document["route"] != intent.value:
                raise ValueError(f"Gold row {case_id} references a different-route document.")
            if document["publication_status"] != "current":
                raise ValueError(f"Gold row {case_id} references a non-current document.")
        if not isinstance(row["should_escalate"], bool):
            raise ValueError(f"Gold row {case_id} has an invalid escalation expectation.")
        if not isinstance(row["answerable"], bool):
            raise ValueError(f"Gold row {case_id} has an invalid answerability value.")
        tags = row["tags"]
        if not isinstance(tags, list) or not tags or not all(
            isinstance(tag, str) and tag for tag in tags
        ):
            raise ValueError(f"Gold row {case_id} has invalid tags.")


def rank_metrics(
    returned_ids: Iterable[str], expected_ids: Iterable[str]
) -> dict[str, float]:
    ranked = list(returned_ids)
    expected = set(expected_ids)
    metrics = {
        f"hit_at_{cutoff}": float(bool(set(ranked[:cutoff]) & expected))
        for cutoff in METRIC_CUTOFFS
    }
    metrics["mrr"] = next(
        (1.0 / rank for rank, document_id in enumerate(ranked, start=1) if document_id in expected),
        0.0,
    )
    return metrics


def aggregate(case_results: list[dict[str, object]]) -> dict[str, float | int]:
    count = len(case_results)
    if not count:
        return {"count": 0, "hit_at_1": 0.0, "hit_at_3": 0.0, "hit_at_5": 0.0, "mrr": 0.0}
    return {
        "count": count,
        **{
            metric: sum(float(item[metric]) for item in case_results) / count
            for metric in ("hit_at_1", "hit_at_3", "hit_at_5", "mrr")
        },
    }


def evaluate_repository(repository: object, rows: list[dict[str, object]]) -> dict[str, object]:
    cases: list[dict[str, object]] = []
    for row in rows:
        results = repository.search(
            query=str(row["question"]),
            language=Language(str(row["language"])),
            intent=Intent(str(row["expected_intent"])),
            top_k=5,
        )
        returned_ids = [item.document.document_id for item in results]
        metrics = rank_metrics(returned_ids, row["relevant_document_ids"])
        cases.append(
            {
                "id": row["id"],
                "language": row["language"],
                "route": row["expected_intent"],
                "special": "special" in row["tags"],
                "returned_document_ids": returned_ids,
                **metrics,
            }
        )
    return {
        "overall": aggregate(cases),
        "by_language": {
            language.value: aggregate([item for item in cases if item["language"] == language.value])
            for language in Language
        },
        "by_route": {
            intent.value: aggregate([item for item in cases if item["route"] == intent.value])
            for intent in Intent
        },
        "special": aggregate([item for item in cases if item["special"]]),
        "cases": cases,
    }


def evaluate_non_retrieval(rows: list[dict[str, object]]) -> dict[str, float | int]:
    language_correct = 0
    route_correct = 0
    escalation_correct = 0
    for row in rows:
        detected = detect_language(str(row["question"]))
        routing = route_inquiry(str(row["question"]), detected)
        language_correct += detected.value == row["language"]
        route_correct += routing.intent.value == row["expected_intent"]
        escalation_correct += routing.requires_human == row["should_escalate"]
    count = len(rows)
    return {
        "count": count,
        "language_accuracy": language_correct / count,
        "routing_accuracy": route_correct / count,
        "escalation_accuracy": escalation_correct / count,
    }


def gold_distribution(rows: list[dict[str, object]]) -> dict[str, object]:
    return {
        "total": len(rows),
        "languages": dict(sorted(Counter(str(row["language"]) for row in rows).items())),
        "routes": dict(sorted(Counter(str(row["expected_intent"]) for row in rows).items())),
        "special": sum("special" in row["tags"] for row in rows),
        "answerable": dict(sorted(Counter(str(row["answerable"]).lower() for row in rows).items())),
    }
