"""Draft generators for offline development and the OpenAI Responses API."""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True, slots=True)
class GenerationResult:
    text: str
    mode: str
    model: str | None
    prompt_version: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost_usd: float | None = None


class MockDraftGenerator:
    """Deterministic local generator used before an API key is configured."""

    mode = "mock"
    model = None
    prompt_version = DEFAULT_PROMPT_VERSION

    def generate(
        self,
        inquiry: str,
        language: Language,
        routing: RoutingDecision,
        documents: list[RetrievedDocument],
    ) -> str:
        return self.generate_with_metadata(inquiry, language, routing, documents).text

    def generate_with_metadata(
        self,
        inquiry: str,
        language: Language,
        routing: RoutingDecision,
        documents: list[RetrievedDocument],
    ) -> GenerationResult:
        if routing.requires_human:
            if language == Language.FRENCH:
                text = (
                    "Merci pour votre message. Cette demande doit être examinée par un "
                    "membre de l'équipe. Nous éviterons de prendre une décision automatique "
                    "et transmettrons votre message pour un suivi humain."
                )
            else:
                text = (
                    "Thank you for your message. This request needs review by a team member. "
                    "We will not make an automated decision and will route it for human follow-up."
                )
        elif not documents:
            if language == Language.FRENCH:
                text = (
                    "Je ne trouve pas d'information approuvée qui réponde avec certitude à "
                    "cette demande. Un membre de l'équipe devra faire le suivi."
                )
            else:
                text = (
                    "I cannot find approved information that answers this request with confidence. "
                    "A team member should follow up."
                )
        else:
            primary = documents[0].document
            if language == Language.FRENCH:
                text = (
                    f"Voici l'information approuvée la plus pertinente : {primary.content} [S1] "
                    "Si votre situation est différente, un membre de l'équipe peut vérifier votre demande."
                )
            else:
                text = (
                    f"Here is the most relevant approved information: {primary.content} [S1] "
                    "If your situation is different, a team member can review your request."
                )
        return GenerationResult(
            text=text,
            mode=self.mode,
            model=self.model,
            prompt_version=self.prompt_version,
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
        return self.generate_with_metadata(inquiry, language, routing, documents).text

    def generate_with_metadata(
        self,
        inquiry: str,
        language: Language,
        routing: RoutingDecision,
        documents: list[RetrievedDocument],
    ) -> GenerationResult:
        rendered = render_prompt(
            self.prompt_version, inquiry, language, routing, documents
        )

        response = self.client.responses.create(
            model=self.model,
            instructions=rendered.instructions,
            input=rendered.input,
            store=False,
        )
        usage = getattr(response, "usage", None)
        return GenerationResult(
            text=response.output_text.strip(),
            mode=self.mode,
            model=self.model,
            prompt_version=self.prompt_version,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            total_tokens=getattr(usage, "total_tokens", None),
            estimated_cost_usd=None,
        )


def build_generator(settings: Settings) -> DraftGenerator:
    return OpenAIDraftGenerator(settings) if settings.use_live_api else MockDraftGenerator()
