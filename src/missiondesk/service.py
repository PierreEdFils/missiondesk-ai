"""End-to-end intake, routing, retrieval, and draft orchestration."""

from __future__ import annotations

from .config import Settings
from .knowledge import KnowledgeRepository
from .language import detect_language
from .llm import DraftGenerator, build_generator
from .models import Citation, MissionDeskResponse
from .routing import route_inquiry


class MissionDeskService:
    def __init__(
        self,
        settings: Settings | None = None,
        repository: KnowledgeRepository | None = None,
        generator: DraftGenerator | None = None,
    ):
        self.settings = settings or Settings.from_env()
        self.repository = repository or KnowledgeRepository.from_json(
            self.settings.knowledge_base_path
        )
        self.generator = generator or build_generator(self.settings)

    def handle(self, inquiry: str) -> MissionDeskResponse:
        cleaned_inquiry = inquiry.strip()
        if len(cleaned_inquiry) < 3:
            raise ValueError("Please enter an inquiry of at least three characters.")

        language = detect_language(cleaned_inquiry)
        routing = route_inquiry(cleaned_inquiry, language)
        retrieved = self.repository.search(
            query=cleaned_inquiry,
            language=language,
            intent=routing.intent,
            top_k=self.settings.top_k,
        )

        escalation_required = routing.requires_human or not retrieved
        escalation_reason = routing.reason
        if not retrieved and not escalation_reason:
            escalation_reason = (
                "Aucune source approuvée pertinente n'a été trouvée."
                if language.value == "fr"
                else "No relevant approved source was found."
            )

        answer = self.generator.generate(
            inquiry=cleaned_inquiry,
            language=language,
            routing=routing,
            documents=retrieved,
        )
        citations = [
            Citation(
                id=item.document.id,
                title=item.document.title,
                url=item.document.source_url,
            )
            for item in retrieved
        ]

        return MissionDeskResponse(
            language=language,
            intent=routing.intent,
            answer=answer,
            citations=citations,
            escalation_required=escalation_required,
            escalation_reason=escalation_reason,
            mode=self.generator.mode,
        )
