"""Domain models shared across the MissionDesk application."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Language(StrEnum):
    ENGLISH = "en"
    FRENCH = "fr"


class Intent(StrEnum):
    SERVICES_ELIGIBILITY = "services_eligibility"
    EVENTS_REGISTRATION = "events_registration"
    VOLUNTEERING = "volunteering"
    MEMBERSHIP_DONATIONS = "membership_donations"
    HUMAN_REVIEW = "human_review"


@dataclass(frozen=True)
class KnowledgeDocument:
    id: str
    title: str
    language: Language
    intent: Intent
    content: str
    source_url: str


@dataclass(frozen=True)
class RetrievedDocument:
    document: KnowledgeDocument
    score: float


@dataclass(frozen=True)
class RoutingDecision:
    intent: Intent
    confidence: float
    requires_human: bool = False
    reason: str | None = None


@dataclass(frozen=True)
class Citation:
    id: str
    title: str
    url: str


@dataclass(frozen=True)
class MissionDeskResponse:
    language: Language
    intent: Intent
    answer: str
    citations: list[Citation] = field(default_factory=list)
    escalation_required: bool = False
    escalation_reason: str | None = None
    mode: str = "mock"
