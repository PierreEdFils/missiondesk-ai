"""Controlled four-way Prompt 5 query rewriting and reranking comparison."""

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
    evaluate_repository,
    gold_distribution,
    load_gold,
    validate_gold,
)
from missiondesk.config import Settings  # noqa: E402
from missiondesk.language import detect_language  # noqa: E402
from missiondesk.models import Intent, Language  # noqa: E402
from missiondesk.rewriting import DeterministicQueryRewriter  # noqa: E402
from missiondesk.routing import route_inquiry  # noqa: E402
from missiondesk.service import MissionDeskService  # noqa: E402


EXPECTED_DATASET_SHA256 = "302b9dd842ae004b5f19910d691f0249eb2a24b642bed25d9656f5a63d2dd7d8"
CONFIGURATIONS = {
    "base": (False, False),
    "rewrite_only": (True, False),
    "rerank_only": (False, True),
    "rewrite_and_rerank": (True, True),
}
MEANINGFUL_MRR_IMPROVEMENT = 0.010


def safety_regression(rows: list[dict[str, object]]) -> dict[str, object]:
    rewriter = DeterministicQueryRewriter()
    failures: list[dict[str, object]] = []
    for row in rows:
        query = str(row["question"])
        original_language = detect_language(query)
        original_routing = route_inquiry(query, original_language)
        rewritten = rewriter.rewrite(query, original_language, original_routing.intent)
        rewritten_language = detect_language(rewritten)
        rewritten_routing = route_inquiry(rewritten, rewritten_language)
        reasons: list[str] = []
        if rewritten_language != original_language:
            reasons.append("language")
        if rewritten_routing.intent != original_routing.intent:
            reasons.append("route")
        if rewritten_routing.requires_human != original_routing.requires_human:
            reasons.append("mandatory_human_review")
        if not rewritten.startswith(query.rstrip()):
            reasons.append("original_semantics_not_retained")
        if reasons:
            failures.append({"id": row["id"], "reasons": reasons})
    return {
        "passed": not failures,
        "cases_checked": len(rows),
        "failure_count": len(failures),
        "failures": failures,
        "focused_unit_tests": "tests/test_prompt5_retrieval.py",
    }


def choose_defaults(
    reports: dict[str, dict[str, object]], safety: dict[str, object]
) -> tuple[str, str]:
    base = reports["base"]["overall"]
    eligible: list[str] = []
    for name, report in reports.items():
        safety_passed = bool(safety["passed"]) or not CONFIGURATIONS[name][0]
        hit3_passed = float(report["overall"]["hit_at_3"]) >= float(base["hit_at_3"])
        report["safety_gate_passed"] = safety_passed and hit3_passed
        if report["safety_gate_passed"]:
            eligible.append(name)
    winner = max(
        eligible,
        key=lambda name: (
            float(reports[name]["overall"]["mrr"]),
            float(reports[name]["overall"]["hit_at_1"]),
            float(reports[name]["overall"]["hit_at_5"]),
            -sum(CONFIGURATIONS[name]),
        ),
    )
    improvement = float(reports[winner]["overall"]["mrr"]) - float(base["mrr"])
    if winner != "base" and improvement < MEANINGFUL_MRR_IMPROVEMENT:
        return "base", (
            f"The best eligible configuration improved MRR by only {improvement:.3f}, below "
            f"the predeclared {MEANINGFUL_MRR_IMPROVEMENT:.3f} complexity threshold."
        )
    if winner == "base":
        return winner, "No eligible enhanced configuration exceeded the base decision metrics."
    return winner, (
        f"It passed the safety and Hit@3 gates and improved MRR by {improvement:.3f}, meeting "
        f"the predeclared {MEANINGFUL_MRR_IMPROVEMENT:.3f} threshold."
    )


def write_artifacts(report: dict[str, object], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "prompt5_comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "prompt5_cases.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "configuration", "id", "language", "route", "special",
                "hit_at_1", "hit_at_3", "hit_at_5", "mrr", "returned_document_ids",
            ],
        )
        writer.writeheader()
        for name in CONFIGURATIONS:
            for case in report["configurations"][name]["cases"]:
                writer.writerow({
                    **case,
                    "configuration": name,
                    "returned_document_ids": "|".join(case["returned_document_ids"]),
                })
    rewrite, rerank = CONFIGURATIONS[report["selected_configuration"]]
    selected = {
        "first_stage_backend": "vector",
        "query_rewriting_enabled": rewrite,
        "reranking_enabled": rerank,
        "configuration": report["selected_configuration"],
        "dataset_sha256": report["dataset_sha256"],
        "reason": report["selection_reason"],
    }
    (output_dir / "selected_prompt5_defaults.json").write_text(
        json.dumps(selected, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Prompt 5 query rewriting and reranking comparison",
        "",
        f"Evaluation date: {report['evaluation_date']}",
        "",
        f"Frozen Prompt 4 dataset SHA256 (canonical LF): `{report['dataset_sha256']}`",
        "",
        "Decision policy was declared before execution: safety and base Hit@3 are hard "
        "gates; then MRR, Hit@1, Hit@5, and operational simplicity. An enhanced default "
        "must improve MRR by at least 0.010.",
        "",
        "| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR | EN Hit@3 | FR Hit@3 | "
        "Special Hit@3 | Mean latency/query (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in CONFIGURATIONS:
        metrics = report["configurations"][name]
        overall = metrics["overall"]
        lines.append(
            f"| {name} | {overall['hit_at_1']:.3f} | {overall['hit_at_3']:.3f} | "
            f"{overall['hit_at_5']:.3f} | {overall['mrr']:.3f} | "
            f"{metrics['by_language']['en']['hit_at_3']:.3f} | "
            f"{metrics['by_language']['fr']['hit_at_3']:.3f} | "
            f"{metrics['special']['hit_at_3']:.3f} | {metrics['mean_latency_ms']:.2f} |"
        )
    rewrite, rerank = CONFIGURATIONS[report["selected_configuration"]]
    safety_label = "PASS" if report["safety_regression"]["passed"] else "FAIL"
    lines.extend(
        [
            "",
            f"Safety regression: **{safety_label}** "
            f"({report['safety_regression']['cases_checked']} cases; "
            f"{report['safety_regression']['failure_count']} failures).",
            "",
            f"Selected configuration: **{report['selected_configuration']}** "
            f"(rewrite {'ON' if rewrite else 'OFF'}, "
            f"rerank {'ON' if rerank else 'OFF'}).",
            "",
            str(report["selection_reason"]),
            "",
            "The reranker requested at least 12 candidates (or four times final top_k), "
            "then rescored the available same-language/route documents with a deterministic "
            "lexical, phrase, and exact-number signal distinct from vector similarity. The "
            "small corpus may contain fewer documents than the requested pool.",
            "",
            "Latency values are local wall-clock context, not production guarantees. Both "
            "the corpus and questions are synthetic; route/language slices are very small; "
            "relevance is document-level; and these results do not measure answer quality, "
            "user satisfaction, or production traffic.",
            "",
            "Rerun from the repository root:",
            "",
            "```powershell",
            "$env:MISSIONDESK_MODE = \"mock\"",
            ".\\.venv\\Scripts\\python.exe evaluation\\compare_prompt5.py",
            "```",
            "",
        ]
    )
    (output_dir / "prompt5_comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    gold_path = PROJECT_ROOT / "evaluation" / "gold_questions.jsonl"
    checksum = dataset_sha256(gold_path)
    if checksum != EXPECTED_DATASET_SHA256:
        raise RuntimeError(
            "Frozen gold dataset checksum changed: "
            f"expected {EXPECTED_DATASET_SHA256}, got {checksum}."
        )
    rows = load_gold(gold_path)
    corpus = json.loads(
        (PROJECT_ROOT / "data" / "processed" / "knowledge_chunks.json").read_text(
            encoding="utf-8"
        )
    )
    validate_gold(rows, corpus)
    safety = safety_regression(rows)
    settings = Settings.from_env()
    reports: dict[str, dict[str, object]] = {}
    for name, (rewrite_enabled, rerank_enabled) in CONFIGURATIONS.items():
        configured = replace(
            settings,
            retrieval_backend="vector",
            top_k=5,
            query_rewriting_enabled=rewrite_enabled,
            reranking_enabled=rerank_enabled,
            rerank_candidate_depth=12,
        )
        service = MissionDeskService(settings=configured)
        started = time.perf_counter()
        try:
            result = evaluate_repository(service.repository, rows)
        finally:
            service.close()
        elapsed = time.perf_counter() - started
        result["elapsed_seconds"] = elapsed
        result["mean_latency_ms"] = elapsed * 1000 / len(rows)
        reports[name] = result
    selected, reason = choose_defaults(reports, safety)
    report = {
        "evaluation_date": date.today().isoformat(),
        "dataset_sha256": checksum,
        "first_stage_backend": "vector",
        "candidate_depth": max(settings.rerank_candidate_depth, 20),
        "selection_policy": {
            "safety_gate": [
                "semantic_regression_passes",
                "language_and_human_review_preserved",
                "hit_at_3_not_below_base",
            ],
            "primary_metric": "mrr",
            "tie_break": ["hit_at_1", "hit_at_5", "latency_complexity_reliability"],
            "meaningful_mrr_improvement": MEANINGFUL_MRR_IMPROVEMENT,
        },
        "gold_distribution": gold_distribution(rows),
        "safety_regression": safety,
        "configurations": reports,
        "selected_configuration": selected,
        "selection_reason": reason,
    }
    write_artifacts(report, PROJECT_ROOT / "evaluation" / "results")
    print(json.dumps({
        "dataset_sha256": checksum,
        "safety_regression": safety,
        "selected_configuration": selected,
        "selection_reason": reason,
        "metrics": {name: value["overall"] for name, value in reports.items()},
        "mean_latency_ms": {name: value["mean_latency_ms"] for name, value in reports.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
