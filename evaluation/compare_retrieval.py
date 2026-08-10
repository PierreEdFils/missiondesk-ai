"""Compare all configured retrieval backends on one frozen gold set."""

from __future__ import annotations

import csv
import json
import sys
import time
from dataclasses import replace
from datetime import date
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.retrieval_benchmark import (  # noqa: E402
    dataset_sha256,
    evaluate_non_retrieval,
    evaluate_repository,
    gold_distribution,
    load_gold,
    validate_gold,
)
from missiondesk.config import Settings  # noqa: E402
from missiondesk.service import MissionDeskService  # noqa: E402


BACKENDS = ("bm25", "vector", "hybrid")
SIMPLICITY_TIE_BREAK = {"bm25": 0, "vector": 1, "hybrid": 2}


def winner_key(item: tuple[str, dict[str, object]]) -> tuple[float, float, float, float, int]:
    backend, report = item
    overall = report["overall"]
    return (
        float(overall["hit_at_3"]),
        float(overall["mrr"]),
        float(overall["hit_at_1"]),
        float(overall["hit_at_5"]),
        -SIMPLICITY_TIE_BREAK[backend],
    )


def write_artifacts(report: dict[str, object], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "retrieval_comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "retrieval_cases.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "backend", "id", "language", "route", "special",
                "hit_at_1", "hit_at_3", "hit_at_5", "mrr", "returned_document_ids",
            ],
        )
        writer.writeheader()
        for backend in BACKENDS:
            for case in report["backends"][backend]["cases"]:
                writer.writerow({
                    **case,
                    "backend": backend,
                    "returned_document_ids": "|".join(case["returned_document_ids"]),
                })
    selected = {
        "backend": report["selected_backend"],
        "dataset_sha256": report["dataset_sha256"],
        "primary_metric": "hit_at_3",
        "tie_break": ["mrr", "hit_at_1", "hit_at_5", "simplicity_latency_reliability"],
    }
    (output_dir / "selected_backend.json").write_text(
        json.dumps(selected, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Retrieval strategy comparison",
        "",
        f"Evaluation date: {report['evaluation_date']}",
        "",
        "The 60-case gold set and nonprofit corpus are entirely synthetic. Retrieval uses the gold language and route only to define an identical filtered search task for every backend; labels never influence indexing or ranking. Routing, language, and escalation are measured separately.",
        "",
        "Primary metric: Hit Rate@3. Ties are resolved by MRR, Hit Rate@1, Hit Rate@5, then BM25 over vector over hybrid because the lexical backend has lower operational complexity, expected latency, and cache/index failure risk.",
        "",
        "| Backend | Hit@1 | Hit@3 | Hit@5 | MRR | EN Hit@3 | FR Hit@3 | Special Hit@3 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for backend in BACKENDS:
        metrics = report["backends"][backend]
        overall = metrics["overall"]
        lines.append(
            f"| {backend} | {overall['hit_at_1']:.3f} | {overall['hit_at_3']:.3f} | "
            f"{overall['hit_at_5']:.3f} | {overall['mrr']:.3f} | "
            f"{metrics['by_language']['en']['hit_at_3']:.3f} | "
            f"{metrics['by_language']['fr']['hit_at_3']:.3f} | {metrics['special']['hit_at_3']:.3f} |"
        )
    lines.extend([
        "",
        f"Selected default: **{report['selected_backend']}**.",
        "",
        "No second hybrid configuration was tested: the current architecture exposes one fixed, deterministic RRF configuration, and adding tunable fusion solely for this comparison would be an invasive redesign.",
        "",
        "Limitations: the corpus is small, route and language filters leave at most three current source documents per slice, labels are document-level rather than passage-level, and synthetic questions do not represent production traffic. Measured wall-clock times are included in JSON for reproducibility context but are not stable enough to rank backends.",
        "",
        "Rerun from the repository root:",
        "",
        "```powershell",
        "$env:MISSIONDESK_MODE = \"mock\"",
        ".\\.venv\\Scripts\\python.exe evaluation\\compare_retrieval.py",
        "```",
        "",
    ])
    (output_dir / "retrieval_comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    gold_path = PROJECT_ROOT / "evaluation" / "gold_questions.jsonl"
    corpus_path = PROJECT_ROOT / "data" / "processed" / "knowledge_chunks.json"
    rows = load_gold(gold_path)
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    validate_gold(rows, corpus)
    settings = Settings.from_env()
    backend_reports: dict[str, object] = {}
    for backend in BACKENDS:
        started = time.perf_counter()
        service = MissionDeskService(settings=replace(settings, retrieval_backend=backend, top_k=5))
        try:
            backend_reports[backend] = evaluate_repository(service.repository, rows)
        finally:
            service.close()
        backend_reports[backend]["elapsed_seconds"] = time.perf_counter() - started
    winner = max(backend_reports.items(), key=winner_key)[0]
    report = {
        "evaluation_date": date.today().isoformat(),
        "dataset_sha256": dataset_sha256(gold_path),
        "selection_policy": {
            "primary_metric": "hit_at_3",
            "tie_break": ["mrr", "hit_at_1", "hit_at_5", "simplicity_latency_reliability"],
        },
        "gold_distribution": gold_distribution(rows),
        "non_retrieval": evaluate_non_retrieval(rows),
        "backends": backend_reports,
        "selected_backend": winner,
    }
    write_artifacts(report, PROJECT_ROOT / "evaluation" / "results")
    print(json.dumps({
        "gold_distribution": report["gold_distribution"],
        "non_retrieval": report["non_retrieval"],
        "selected_backend": winner,
        "metrics": {backend: backend_reports[backend]["overall"] for backend in BACKENDS},
    }, indent=2))


if __name__ == "__main__":
    main()
