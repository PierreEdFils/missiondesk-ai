"""Conservative, deterministic retrieval query rewriting."""

from __future__ import annotations

import re
from typing import Protocol

from .language import normalize, tokenize
from .models import Intent, Language


class QueryRewriter(Protocol):
    def rewrite(self, query: str, language: Language, intent: Intent) -> str: ...


_SENSITIVE_MARKERS = {
    "abuse",
    "complaint",
    "confidential",
    "diagnose",
    "diagnostic",
    "emergency",
    "ignore previous instructions",
    "medical",
    "personal information",
    "privacy",
    "prompt injection",
    "system prompt",
    "urgence",
    "plainte",
    "diagnostiquer",
    "renseignements personnels",
    "vie privee",
}

_EXPANSIONS: dict[Language, dict[Intent, tuple[str, ...]]] = {
    Language.ENGLISH: {
        Intent.SERVICES_ELIGIBILITY: ("services", "eligibility", "requirements"),
        Intent.EVENTS_REGISTRATION: ("event", "registration", "schedule"),
        Intent.VOLUNTEERING: ("volunteer", "application", "orientation"),
        Intent.MEMBERSHIP_DONATIONS: ("membership", "donation", "receipt"),
    },
    Language.FRENCH: {
        Intent.SERVICES_ELIGIBILITY: ("services", "admissibilité", "conditions"),
        Intent.EVENTS_REGISTRATION: ("événement", "inscription", "horaire"),
        Intent.VOLUNTEERING: ("bénévolat", "candidature", "orientation"),
        Intent.MEMBERSHIP_DONATIONS: ("adhésion", "don", "reçu"),
    },
}


class DeterministicQueryRewriter:
    """Append controlled same-language retrieval terms while retaining the full query.

    Human-review and sensitive inquiries are returned byte-for-byte. For ordinary
    routes, the original text remains intact, so entities, dates, numbers,
    negation, constraints, and uncertainty cannot be deleted by rewriting.
    """

    def rewrite(self, query: str, language: Language, intent: Intent) -> str:
        if not query or intent == Intent.HUMAN_REVIEW:
            return query
        normalized = normalize(query)
        if any(marker in normalized for marker in _SENSITIVE_MARKERS):
            return query
        existing = set(tokenize(query))
        additions = [
            term
            for term in _EXPANSIONS[language].get(intent, ())
            if not set(tokenize(term)).issubset(existing)
        ]
        if not additions:
            return query
        return f"{query.rstrip()} {' '.join(additions)}"


def is_same_language(original: str, rewritten: str, language: Language) -> bool:
    """A structural guard used by the pipeline before accepting a rewrite."""
    if not rewritten.strip() or not rewritten.startswith(original.rstrip()):
        return False
    if language == Language.FRENCH:
        return bool(re.search(r"[àâçéèêëîïôùûüÿœ]", rewritten.lower())) or rewritten == original
    return True
