"""Small deterministic EN/FR language detector for the intake MVP."""

from __future__ import annotations

import re
import unicodedata

from .models import Language


FRENCH_MARKERS = {
    "aider",
    "adhesion",
    "benevole",
    "bonjour",
    "comment",
    "don",
    "evenement",
    "inscription",
    "je",
    "membre",
    "merci",
    "nous",
    "pour",
    "service",
    "suis",
    "un",
    "une",
    "vous",
    "voudrais",
}

ENGLISH_MARKERS = {
    "a",
    "am",
    "can",
    "donate",
    "event",
    "hello",
    "help",
    "how",
    "i",
    "join",
    "member",
    "register",
    "service",
    "thank",
    "the",
    "to",
    "volunteer",
    "want",
    "you",
}


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize(text))


def detect_language(text: str) -> Language:
    tokens = tokenize(text)
    french_score = sum(token in FRENCH_MARKERS for token in tokens)
    english_score = sum(token in ENGLISH_MARKERS for token in tokens)

    if any(char in text.lower() for char in "àâçéèêëîïôùûüÿœ"):
        french_score += 2

    return Language.FRENCH if french_score > english_score else Language.ENGLISH
