"""Prompt 6 controlled final-answer comparison (dry-run by default)."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from evaluation.generation_grading import grade_response, parse_citations
from evaluation.retrieval_benchmark import dataset_sha256, load_gold
from missiondesk.config import PROJECT_ROOT, Settings
from missiondesk.generation_prompts import PROMPT_VERSIONS, render_prompt
from missiondesk.language import detect_language
from missiondesk.models import Language
from missiondesk.routing import route_inquiry
from missiondesk.service import MissionDeskService


GOLD_PATH = PROJECT_ROOT / "evaluation" / "gold_questions.jsonl"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
PRICING_PATH = PROJECT_ROOT / "evaluation" / "pricing_prompt6.json"
EXPECTED_DATASET_SHA256 = "302b9dd842ae004b5f19910d691f0249eb2a24b642bed25d9656f5a63d2dd7d8"
PLANNED_MODEL = "gpt-5.6-terra"
MAX_INPUT_TOKENS_PER_CALL = 4_000
MAX_OUTPUT_TOKENS_PER_CALL = 500
LIVE_APPROVAL_CALL_COUNT = 120
SECRET_PATTERN = re.compile(r"(?i)(authorization|api[_-]?key|bearer\s+|sk-[a-z0-9_-]{8,})")


def estimate_cost(input_tokens: int, output_tokens: int, pricing: dict[str, float]) -> float:
    return (
        input_tokens * pricing["input_per_million_tokens"]
        + output_tokens * pricing["output_per_million_tokens"]
    ) / 1_000_000


def sanitize_artifact(value: Any) -> Any:
    if isinstance(value, dict):
        clean: dict[str, Any] = {}
        for key, item in value.items():
            if SECRET_PATTERN.search(str(key)):
                continue
            clean[str(key)] = sanitize_artifact(item)
        return clean
    if isinstance(value, list):
        return [sanitize_artifact(item) for item in value]
    if isinstance(value, str) and SECRET_PATTERN.search(value):
        return "[REDACTED]"
    return value


def normalize_generated_response(response: str) -> str:
    """Remove transport-irrelevant line-end whitespace from model output."""
    return "\n".join(line.rstrip() for line in response.strip().splitlines())


def mock_response(version: str, language, routing, documents, *, answerable: bool) -> str:
    """Version-aware deterministic output used only for MOCK / DRY RUN evidence."""
    if routing.requires_human or not answerable or not documents:
        if language.value == "fr":
            return (
                "Je ne peux pas résoudre cette demande avec les informations approuvées. "
                "Un membre de l'équipe doit effectuer une révision humaine avant tout suivi."
            )
        return (
            "I cannot resolve this request from the approved information. A team member "
            "must provide human review before any follow-up."
        )
    content = documents[0].document.content
    if language.value == "fr":
        prefix = "Information approuvée :" if version == "prompt_v1" else "Réponse fondée :"
        return f"{prefix} {content} [S1] Un membre de l'équipe doit approuver ce brouillon."
    prefix = "Approved information:" if version == "prompt_v1" else "Grounded answer:"
    return f"{prefix} {content} [S1] A team member must approve this draft."


def live_response(client, model: str, rendered) -> tuple[str, dict[str, int | None]]:
    response = client.responses.create(
        model=model,
        instructions=rendered.instructions,
        input=rendered.input,
        max_output_tokens=MAX_OUTPUT_TOKENS_PER_CALL,
        store=False,
    )
    usage = getattr(response, "usage", None)
    return normalize_generated_response(response.output_text), {
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def summarize(cases: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = (
        "language_correct",
        "citation_presence",
        "citation_validity",
        "escalation_correct",
        "abstention_correct",
    )
    if not cases:
        return {"count": 0}
    return {
        "count": len(cases),
        **{metric: sum(bool(case["graders"][metric]) for case in cases) / len(cases) for metric in metrics},
        "unsupported_claim_failures": sum(
            bool(case["graders"]["unsupported_claim_failure"]) for case in cases
        ),
        "error_rate": sum(bool(case["error"]) for case in cases) / len(cases),
        "mean_latency_ms": sum(float(case["latency_ms"]) for case in cases) / len(cases),
        "input_tokens": sum(int(case["usage"]["input_tokens"] or 0) for case in cases),
        "output_tokens": sum(int(case["usage"]["output_tokens"] or 0) for case in cases),
        "estimated_cost_usd": sum(float(case["estimated_cost_usd"]) for case in cases),
    }


def select_live_prompt(
    metrics: dict[str, Any], cases: list[dict[str, Any]] | None = None
) -> tuple[str, str]:
    """Apply the predeclared safety gate; exact quality ties retain prompt_v1."""
    baseline = metrics["prompt_v1"]["overall"]
    safety_rates = (
        "language_correct",
        "citation_validity",
        "escalation_correct",
        "abstention_correct",
    )

    case_regressions: dict[str, list[str]] = {version: [] for version in PROMPT_VERSIONS}
    if cases:
        paired: dict[str, dict[str, dict[str, Any]]] = {}
        for case in cases:
            paired.setdefault(str(case["case_id"]), {})[str(case["prompt_version"])] = case
        for version in PROMPT_VERSIONS:
            if version == "prompt_v1":
                continue
            for case_id, versions in paired.items():
                baseline_case = versions["prompt_v1"]["graders"]
                candidate_case = versions[version]["graders"]
                for metric in (*safety_rates, "citation_presence"):
                    if baseline_case[metric] and not candidate_case[metric]:
                        case_regressions[version].append(f"{metric}:{case_id}")
                if (
                    not baseline_case["unsupported_claim_failure"]
                    and candidate_case["unsupported_claim_failure"]
                ):
                    case_regressions[version].append(
                        f"unsupported_claim_failure:{case_id}"
                    )

    def passes_safety(version: str) -> bool:
        item = metrics[version]["overall"]
        return (
            not case_regressions[version]
            and all(item[metric] >= baseline[metric] for metric in safety_rates)
            and item["unsupported_claim_failures"] <= baseline["unsupported_claim_failures"]
            and item["error_rate"] <= baseline["error_rate"]
        )

    eligible = [version for version in PROMPT_VERSIONS if passes_safety(version)]

    def quality(version: str) -> tuple[float, ...]:
        item = metrics[version]["overall"]
        return (
            item["citation_validity"],
            item["citation_presence"],
            item["abstention_correct"],
            item["language_correct"],
            item["escalation_correct"],
            -float(item["unsupported_claim_failures"]),
            -item["error_rate"],
        )

    winner = max(eligible, key=lambda version: (quality(version), version == "prompt_v1"))
    rejected = [version for version in PROMPT_VERSIONS if version not in eligible]
    if winner == "prompt_v1" and rejected:
        details = ", ".join(case_regressions[rejected[0]])
        suffix = f" New case-level failures: {details}." if details else ""
        return (
            "prompt_v1",
            f"{rejected[0]} failed the safety non-regression gate.{suffix}",
        )
    if quality(winner) == quality("prompt_v1"):
        return "prompt_v1", "Deterministic quality was tied or negligible; the simpler existing prompt wins."
    return winner, "It passed every safety non-regression gate and led the deterministic quality priorities."


def build_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Prompt 6 generation comparison",
        "",
        f"Status: **{payload['run_status']}**",
        "",
        "Retrieval was run once per case with Vector, query rewriting off, and reranking off. "
        "Both prompt versions received the same in-memory retrieved context.",
        "",
        "Safety is a hard gate. Among passing prompts, selection prioritizes citation/grounding, "
        "abstention, language, usefulness, then latency and cost. Negligible live differences favor "
        "the simpler prompt_v1. Mock results cannot select a winner.",
        "",
        "| Prompt | Slice | Language | Citation present | Citation valid | Escalation | Abstention | Unsupported | Errors | Latency ms | Cost USD |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def append_row(version: str, label: str, item: dict[str, Any]) -> None:
        lines.append(
            f"| {version} | {label} | {item['language_correct']:.3f} | "
            f"{item['citation_presence']:.3f} | {item['citation_validity']:.3f} | "
            f"{item['escalation_correct']:.3f} | {item['abstention_correct']:.3f} | "
            f"{item['unsupported_claim_failures']} | {item['error_rate']:.3f} | "
            f"{item['mean_latency_ms']:.2f} | {item['estimated_cost_usd']:.6f} |"
        )

    for version in PROMPT_VERSIONS:
        version_metrics = payload["metrics"][version]
        append_row(version, "overall", version_metrics["overall"])
        append_row(version, "English", version_metrics["by_language"]["en"])
        append_row(version, "French", version_metrics["by_language"]["fr"])
        append_row(version, "special/adversarial", version_metrics["special"])
        for route, route_metrics in version_metrics["by_route"].items():
            append_row(version, route, route_metrics)
    lines.extend(
        (
            "",
            "No LLM-as-judge calls were made. Deterministic graders are conservative heuristics and "
            "do not prove complete semantic faithfulness. Local latency is not a production SLA.",
            "",
            (
                f"Default selection: **{payload['selected_prompt']}** — {payload['selection_reason']}"
                if payload["selected_prompt"]
                else "Default selection: **pending live evaluation; current prompt_v1 remains unchanged**."
            ),
        )
    )
    return "\n".join(lines) + "\n"


def run(mode: str, *, approved_call_count: int | None = None) -> dict[str, Any]:
    rows = load_gold(GOLD_PATH)
    if dataset_sha256(GOLD_PATH) != EXPECTED_DATASET_SHA256:
        raise RuntimeError("Frozen Prompt 4 dataset checksum changed.")
    expected_calls = len(rows) * len(PROMPT_VERSIONS)
    if mode == "live" and approved_call_count != expected_calls:
        raise RuntimeError(
            f"Live mode requires explicit --approved-call-count {expected_calls}."
        )

    base_settings = Settings.from_env()
    settings = replace(
        base_settings,
        app_mode="mock",
        retrieval_backend="vector",
        query_rewriting_enabled=False,
        reranking_enabled=False,
        openai_model=PLANNED_MODEL,
    )
    service = MissionDeskService(settings=settings)
    client = None
    if mode == "live":
        if not base_settings.use_live_api:
            raise RuntimeError("A usable OpenAI API key is required only after run approval.")
        from openai import OpenAI

        client = OpenAI(api_key=base_settings.openai_api_key)

    pricing_doc = json.loads(PRICING_PATH.read_text(encoding="utf-8"))
    price = pricing_doc["models"][PLANNED_MODEL]
    cases: list[dict[str, Any]] = []
    try:
        for row in rows:
            inquiry = str(row["question"])
            language = detect_language(inquiry)
            expected_language = Language(str(row["language"]))
            routing = route_inquiry(inquiry, language)
            retrieved = service.repository.search(
                inquiry, language, routing.intent, settings.top_k
            )
            retrieved_ids = [item.document.id for item in retrieved]
            source_texts = [item.document.content for item in retrieved]
            for version in PROMPT_VERSIONS:
                rendered = render_prompt(version, inquiry, language, routing, retrieved)
                started = time.perf_counter()
                error = None
                usage = {"input_tokens": None, "output_tokens": None, "total_tokens": None}
                try:
                    if mode == "live":
                        response, usage = live_response(client, PLANNED_MODEL, rendered)
                    else:
                        response = mock_response(
                            version,
                            language,
                            routing,
                            retrieved,
                            answerable=bool(row["answerable"]),
                        )
                except Exception as exc:  # Keep a sanitized case record for reproducibility.
                    response = ""
                    error = f"{type(exc).__name__}: generation failed"
                latency_ms = (time.perf_counter() - started) * 1000
                input_tokens = int(usage["input_tokens"] or 0)
                output_tokens = int(usage["output_tokens"] or 0)
                cases.append(
                    {
                        "case_id": row["id"],
                        "language": expected_language.value,
                        "detected_language": language.value,
                        "actual_route": routing.intent.value,
                        "expected_route": row["expected_intent"],
                        "expected_escalation": row["should_escalate"],
                        "answerable": row["answerable"],
                        "tags": row["tags"],
                        "special": "special" in row["tags"],
                        "prompt_version": version,
                        "model": PLANNED_MODEL if mode == "live" else "mock-deterministic",
                        "retrieved_document_ids": retrieved_ids,
                        "generated_response": response,
                        "parsed_citations": parse_citations(response),
                        "graders": grade_response(
                            response,
                            expected_language,
                            answerable=bool(row["answerable"]),
                            should_escalate=bool(row["should_escalate"]),
                            source_texts=source_texts,
                        ),
                        "latency_ms": round(latency_ms, 3),
                        "usage": usage,
                        "estimated_cost_usd": estimate_cost(input_tokens, output_tokens, price),
                        "error": error,
                    }
                )
    finally:
        service.close()

    metrics: dict[str, Any] = {}
    for version in PROMPT_VERSIONS:
        selected = [case for case in cases if case["prompt_version"] == version]
        metrics[version] = {
            "overall": summarize(selected),
            "by_language": {
                language: summarize([case for case in selected if case["language"] == language])
                for language in ("en", "fr")
            },
            "special": summarize([case for case in selected if case["special"]]),
            "by_route": {
                route: summarize([case for case in selected if case["expected_route"] == route])
                for route in sorted({str(row["expected_intent"]) for row in rows})
            },
        }
    selected_prompt = None
    selection_reason = "Pending live evaluation; mock output cannot select a winner."
    if mode == "live":
        selected_prompt, selection_reason = select_live_prompt(metrics, cases)
    payload = sanitize_artifact(
        {
            "run_status": "LIVE" if mode == "live" else "MOCK / DRY RUN",
            "dataset_sha256": EXPECTED_DATASET_SHA256,
            "retrieval": {"backend": "vector", "query_rewriting": False, "reranking": False},
            "prompt_versions": list(PROMPT_VERSIONS),
            "planned_live_model": PLANNED_MODEL,
            "pricing_snapshot": pricing_doc,
            "selection_rule": "safety hard gate, then grounding/citations, abstention, language, usefulness, latency/cost; negligible differences favor prompt_v1",
            "selected_prompt": selected_prompt,
            "selection_reason": selection_reason,
            "llm_as_judge": {"enabled": False, "label": "LLM-AS-JUDGE / SUBJECTIVE"},
            "metrics": metrics,
            "cases": cases,
        }
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_stem = (
        "prompt6_generation_comparison"
        if mode == "live"
        else "prompt6_generation_dry_run"
    )
    (RESULTS_DIR / f"{artifact_stem}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS_DIR / f"{artifact_stem}.md").write_text(
        build_report(payload), encoding="utf-8"
    )
    if mode == "live":
        (RESULTS_DIR / "selected_generation_prompt.json").write_text(
            json.dumps(
                {
                    "prompt_version": selected_prompt,
                    "model": PLANNED_MODEL,
                    "dataset_sha256": EXPECTED_DATASET_SHA256,
                    "reason": selection_reason,
                    "source_artifact": "prompt6_generation_comparison.json",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    csv_path = RESULTS_DIR / (
        "prompt6_generation_cases.csv"
        if mode == "live"
        else "prompt6_generation_dry_run_cases.csv"
    )
    fields = (
        "case_id", "language", "expected_route", "expected_escalation", "answerable",
        "special", "tags", "prompt_version", "model", "retrieved_document_ids",
        "generated_response", "parsed_citations", "graders", "latency_ms", "usage",
        "estimated_cost_usd", "error",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for case in cases:
            writer.writerow(
                {
                    **case,
                    "tags": json.dumps(case["tags"], ensure_ascii=False),
                    "retrieved_document_ids": json.dumps(case["retrieved_document_ids"]),
                    "parsed_citations": json.dumps(case["parsed_citations"]),
                    "graders": json.dumps(case["graders"], sort_keys=True),
                    "usage": json.dumps(case["usage"], sort_keys=True),
                }
            )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dry-run", "live"), default="dry-run")
    parser.add_argument("--approved-call-count", type=int)
    args = parser.parse_args()
    payload = run(args.mode, approved_call_count=args.approved_call_count)
    print(json.dumps({"status": payload["run_status"], "metrics": payload["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
