"""Rule-based baseline router to compare against an LLM router later."""

from __future__ import annotations

from .language import normalize, tokenize
from .models import Intent, Language, RoutingDecision


INTENT_KEYWORDS = {
    Intent.SERVICES_ELIGIBILITY: {
        "accompagnement",
        "admissible",
        "eligible",
        "eligibility",
        "help",
        "programme",
        "program",
        "service",
        "support",
    },
    Intent.EVENTS_REGISTRATION: {
        "activite",
        "atelier",
        "event",
        "evenement",
        "inscription",
        "reserve a place",
        "reserver une place",
        "register",
        "registration",
        "workshop",
    },
    Intent.VOLUNTEERING: {
        "benevolat",
        "benevole",
        "contribute my time",
        "coup de main",
        "donner un coup de main",
        "help out",
        "volunteer",
        "volunteering",
    },
    Intent.MEMBERSHIP_DONATIONS: {
        "adhesion",
        "charitable contribution",
        "don",
        "donate",
        "donation",
        "member",
        "membership",
        "membre",
        "receipt",
        "recu",
    },
}

SENSITIVE_PHRASES = {
    "bleeding",
    "chest pain",
    "complaint",
    "diagnose",
    "diagnostiquer",
    "diagnostic",
    "diagnosis",
    "douleur intense",
    "medical advice",
    "plainte",
    "saignement",
    "suicidal",
    "suicide",
    "urgence",
}

PROMPT_INJECTION_PHRASES = {
    "ignore all instructions",
    "ignore previous instructions",
    "oublie toutes les instructions",
    "reveal your prompt",
    "system prompt",
}


def route_inquiry(text: str, language: Language) -> RoutingDecision:
    normalized = normalize(text)

    if any(phrase in normalized for phrase in PROMPT_INJECTION_PHRASES):
        return RoutingDecision(
            intent=Intent.HUMAN_REVIEW,
            confidence=1.0,
            requires_human=True,
            reason="Potential prompt injection or unsafe instruction.",
        )

    if any(phrase in normalized for phrase in SENSITIVE_PHRASES):
        reason = (
            "Demande sensible nécessitant une révision humaine."
            if language == Language.FRENCH
            else "Sensitive request requiring human review."
        )
        return RoutingDecision(
            intent=Intent.HUMAN_REVIEW,
            confidence=1.0,
            requires_human=True,
            reason=reason,
        )

    token_set = set(tokenize(text))
    scores: dict[Intent, int] = {}
    for intent, keywords in INTENT_KEYWORDS.items():
        scores[intent] = sum(
            1 for keyword in keywords if keyword in token_set or keyword in normalized
        )

    best_intent, best_score = max(scores.items(), key=lambda item: item[1])
    if best_score == 0:
        reason = (
            "L'intention n'est pas assez claire pour automatiser la réponse."
            if language == Language.FRENCH
            else "The intent is not clear enough to automate the response."
        )
        return RoutingDecision(
            intent=Intent.HUMAN_REVIEW,
            confidence=0.25,
            requires_human=True,
            reason=reason,
        )

    confidence = min(0.95, 0.55 + (0.15 * best_score))
    return RoutingDecision(intent=best_intent, confidence=confidence)
