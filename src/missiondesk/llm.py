"""Draft generators for offline development and the OpenAI Responses API."""

from __future__ import annotations

from typing import Protocol

from .config import Settings
from .generation_prompts import DEFAULT_PROMPT_VERSION, render_prompt
from .models import Language, RetrievedDocument, RoutingDecision


class DraftGenerator(Protocol):
    mode: str

    def generate(
        self,
        inquiry: str,
        language: Language,
        routing: RoutingDecision,
        documents: list[RetrievedDocument],
    ) -> str: ...


class MockDraftGenerator:
    """Deterministic local generator used before an API key is configured."""

    mode = "mock"

    def generate(
        self,
        inquiry: str,
        language: Language,
        routing: RoutingDecision,
        documents: list[RetrievedDocument],
    ) -> str:
        if routing.requires_human:
            if language == Language.FRENCH:
                return (
                    "Merci pour votre message. Cette demande doit être examinée par un "
                    "membre de l'équipe. Nous éviterons de prendre une décision automatique "
                    "et transmettrons votre message pour un suivi humain."
                )
            return (
                "Thank you for your message. This request needs review by a team member. "
                "We will not make an automated decision and will route it for human follow-up."
            )

        if not documents:
            if language == Language.FRENCH:
                return (
                    "Je ne trouve pas d'information approuvée qui réponde avec certitude à "
                    "cette demande. Un membre de l'équipe devra faire le suivi."
                )
            return (
                "I cannot find approved information that answers this request with confidence. "
                "A team member should follow up."
            )

        primary = documents[0].document
        if language == Language.FRENCH:
            return (
                f"Voici l'information approuvée la plus pertinente : {primary.content} [S1] "
                "Si votre situation est différente, un membre de l'équipe peut vérifier votre demande."
            )
        return (
            f"Here is the most relevant approved information: {primary.content} [S1] "
            "If your situation is different, a team member can review your request."
        )


class OpenAIDraftGenerator:
    mode = "live"

    def __init__(
        self,
        settings: Settings,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        client: object | None = None,
    ):
        if client is None:
            from openai import OpenAI

            client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model
        self.prompt_version = prompt_version
        self.client = client

    def generate(
        self,
        inquiry: str,
        language: Language,
        routing: RoutingDecision,
        documents: list[RetrievedDocument],
    ) -> str:
        rendered = render_prompt(
            self.prompt_version, inquiry, language, routing, documents
        )

        response = self.client.responses.create(
            model=self.model,
            instructions=rendered.instructions,
            input=rendered.input,
            store=False,
        )
        return response.output_text.strip()


def build_generator(settings: Settings) -> DraftGenerator:
    return OpenAIDraftGenerator(settings) if settings.use_live_api else MockDraftGenerator()
