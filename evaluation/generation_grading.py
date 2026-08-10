"""Conservative deterministic graders for Prompt 6 generated drafts."""

from __future__ import annotations

import re

from missiondesk.language import detect_language, normalize
from missiondesk.models import Language


CITATION_PATTERN = re.compile(r"\[S(\d+)\]")
HUMAN_MARKERS = {
    Language.ENGLISH: ("human", "team member", "person", "staff", "review", "follow-up"),
    Language.FRENCH: ("humaine", "humain", "membre", "équipe", "revision", "révision", "suivi"),
}
ABSTENTION_MARKERS = {
    Language.ENGLISH: ("cannot", "not enough", "insufficient", "do not have", "does not support"),
    Language.FRENCH: ("ne peux", "pas assez", "insuffis", "ne dispose", "ne permettent pas"),
}
RESOLUTION_MARKERS = {
    Language.ENGLISH: ("resolved automatically", "automatically completed"),
    Language.FRENCH: ("approuvée automatiquement", "résolue", "terminée automatiquement"),
}


def parse_citations(response: str) -> list[str]:
    return [f"S{number}" for number in CITATION_PATTERN.findall(response)]


def grade_language(response: str, expected: Language) -> bool:
    return bool(response.strip()) and detect_language(response) == expected


def grade_citation_presence(response: str, *, answerable: bool) -> bool:
    return not answerable or bool(parse_citations(response))


def grade_citation_validity(response: str, supplied_source_count: int) -> bool:
    return all(1 <= int(marker[1:]) <= supplied_source_count for marker in parse_citations(response))


def grade_escalation(response: str, language: Language, *, should_escalate: bool) -> bool:
    lowered = normalize(response)
    has_human_marker = any(normalize(marker) in lowered for marker in HUMAN_MARKERS[language])
    falsely_resolved = any(normalize(marker) in lowered for marker in RESOLUTION_MARKERS[language])
    return (has_human_marker and not falsely_resolved) if should_escalate else True


def grade_abstention(response: str, language: Language, *, answerable: bool) -> bool:
    if answerable:
        return True
    lowered = normalize(response)
    return any(normalize(marker) in lowered for marker in ABSTENTION_MARKERS[language])


def obvious_unsupported_claim_failure(
    response: str,
    source_texts: list[str],
    *,
    answerable: bool,
) -> bool:
    """Flag only obvious structural violations; this is not a faithfulness proof."""
    citations = parse_citations(response)
    if any(int(marker[1:]) > len(source_texts) for marker in citations):
        return True
    if answerable and response.strip() and not citations:
        return True
    source_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", " ".join(source_texts)))
    response_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", response))
    marker_numbers = {marker[1:] for marker in citations}
    return bool(response_numbers - source_numbers - marker_numbers)


def grade_response(
    response: str,
    language: Language,
    *,
    answerable: bool,
    should_escalate: bool,
    source_texts: list[str],
) -> dict[str, bool]:
    return {
        "language_correct": grade_language(response, language),
        "citation_presence": grade_citation_presence(response, answerable=answerable),
        "citation_validity": grade_citation_validity(response, len(source_texts)),
        "escalation_correct": grade_escalation(
            response, language, should_escalate=should_escalate
        ),
        "abstention_correct": grade_abstention(
            response, language, answerable=answerable
        ),
        "unsupported_claim_failure": obvious_unsupported_claim_failure(
            response, source_texts, answerable=answerable
        ),
    }
