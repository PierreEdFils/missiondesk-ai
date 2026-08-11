"""End-to-end intake, routing, retrieval, and draft orchestration."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from time import perf_counter_ns
from uuid import UUID, uuid4

from .config import Settings
from .generation_prompts import DEFAULT_PROMPT_VERSION
from .knowledge import KnowledgeRepository, RetrievalRepository
from .language import detect_language
from .llm import DraftGenerator, GenerationResult, build_generator
from .models import Citation, MissionDeskResponse
from .observability import (
    InteractionTrace,
    NullObservabilityStore,
    ObservabilityStore,
    build_observability_store,
    new_feedback,
)
from .retrieval_pipeline import RetrievalPipeline
from .routing import route_inquiry


LOGGER = logging.getLogger(__name__)


class MissionDeskService:
    def __init__(
        self,
        settings: Settings | None = None,
        repository: RetrievalRepository | None = None,
        generator: DraftGenerator | None = None,
        observability_store: ObservabilityStore | None = None,
    ):
        self.settings = settings or Settings.from_env()
        first_stage = repository or self._build_repository()
        self.repository = (
            RetrievalPipeline(
                first_stage,
                rewrite_enabled=self.settings.query_rewriting_enabled,
                rerank_enabled=self.settings.reranking_enabled,
                candidate_depth=self.settings.rerank_candidate_depth,
            )
            if self.settings.query_rewriting_enabled or self.settings.reranking_enabled
            else first_stage
        )
        self.generator = generator or build_generator(self.settings)
        self.observability_store = observability_store or build_observability_store(
            self.settings
        )

    @property
    def monitoring_available(self) -> bool:
        return self.settings.monitoring_enabled and not isinstance(
            self.observability_store, NullObservabilityStore
        )

    def _build_repository(self) -> RetrievalRepository:
        if self.settings.retrieval_backend == "bm25":
            return KnowledgeRepository.from_path(self.settings.knowledge_base_path)
        if self.settings.retrieval_backend == "vector":
            from .vector_retrieval import VectorKnowledgeRepository

            return VectorKnowledgeRepository(
                qdrant_path=self.settings.qdrant_path,
                collection=self.settings.vector_collection,
                model_name=self.settings.embedding_model,
                cache_dir=self.settings.embedding_cache_dir,
            )
        if self.settings.retrieval_backend == "hybrid":
            from .vector_retrieval import VectorKnowledgeRepository
            from .hybrid_retrieval import HybridKnowledgeRepository

            lexical_repo = KnowledgeRepository.from_path(self.settings.knowledge_base_path)
            vector_repo = VectorKnowledgeRepository(
                qdrant_path=self.settings.qdrant_path,
                collection=self.settings.vector_collection,
                model_name=self.settings.embedding_model,
                cache_dir=self.settings.embedding_cache_dir,
            )
            return HybridKnowledgeRepository(lexical_repo, vector_repo)
        raise ValueError("RETRIEVAL_BACKEND must be bm25, vector, or hybrid.")

    def close(self) -> None:
        close = getattr(self.repository, "close", None)
        if close is not None:
            close()
        self.observability_store.close()

    def _persist_trace(self, trace: InteractionTrace) -> None:
        if not self.settings.monitoring_enabled:
            return
        try:
            self.observability_store.save_trace(trace)
        except Exception as exc:  # Monitoring must never change the response path.
            LOGGER.warning("Monitoring trace persistence failed (%s).", type(exc).__name__)

    def submit_feedback(self, trace_id: str, rating: str) -> bool:
        """Persist one explicit rating; return False when monitoring is unavailable."""
        try:
            UUID(trace_id)
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError("Feedback requires a valid trace ID.") from exc
        feedback = new_feedback(trace_id, rating)
        if not self.monitoring_available:
            return False
        try:
            return self.observability_store.save_feedback(feedback)
        except Exception as exc:  # Feedback failure is visible to the UI but not fatal.
            LOGGER.warning("Monitoring feedback persistence failed (%s).", type(exc).__name__)
            return False

    def handle(self, inquiry: str) -> MissionDeskResponse:
        trace_id = str(uuid4())
        created_at = datetime.now(timezone.utc)
        started_ns = perf_counter_ns()
        inquiry_char_count = len(inquiry.strip()) if isinstance(inquiry, str) else 0
        language = None
        routing = None
        retrieved = []
        escalation_required = None
        escalation_reason = None
        retrieval_latency_ms = None
        generation_latency_ms = None
        generation_result = None
        response = None

        try:
            cleaned_inquiry = inquiry.strip()
            if len(cleaned_inquiry) < 3:
                raise ValueError("Please enter an inquiry of at least three characters.")

            language = detect_language(cleaned_inquiry)
            routing = route_inquiry(cleaned_inquiry, language)
            retrieval_started_ns = perf_counter_ns()
            try:
                retrieved = self.repository.search(
                    query=cleaned_inquiry,
                    language=language,
                    intent=routing.intent,
                    top_k=self.settings.top_k,
                )
            finally:
                retrieval_latency_ms = (perf_counter_ns() - retrieval_started_ns) / 1_000_000

            escalation_required = routing.requires_human or not retrieved
            escalation_reason = routing.reason
            if not retrieved and not escalation_reason:
                escalation_reason = (
                    "Aucune source approuvée pertinente n'a été trouvée."
                    if language.value == "fr"
                    else "No relevant approved source was found."
                )

            generation_started_ns = perf_counter_ns()
            try:
                generate_with_metadata = getattr(
                    self.generator, "generate_with_metadata", None
                )
                if callable(generate_with_metadata):
                    generation_result = generate_with_metadata(
                        cleaned_inquiry, language, routing, retrieved
                    )
                else:
                    generation_result = GenerationResult(
                        text=self.generator.generate(
                            inquiry=cleaned_inquiry,
                            language=language,
                            routing=routing,
                            documents=retrieved,
                        ),
                        mode=self.generator.mode,
                        model=getattr(self.generator, "model", None),
                        prompt_version=getattr(
                            self.generator, "prompt_version", DEFAULT_PROMPT_VERSION
                        ),
                    )
            finally:
                generation_latency_ms = (perf_counter_ns() - generation_started_ns) / 1_000_000

            citations = [
                Citation(
                    id=item.document.id,
                    title=item.document.title,
                    url=item.document.source_url,
                )
                for item in retrieved
            ]

            response = MissionDeskResponse(
                language=language,
                intent=routing.intent,
                answer=generation_result.text,
                citations=citations,
                escalation_required=escalation_required,
                escalation_reason=escalation_reason,
                mode=generation_result.mode,
                retrieval_backend=self.settings.retrieval_backend,
                trace_id=trace_id,
            )
        except Exception as exc:
            self._persist_trace(
                self._build_trace(
                    trace_id=trace_id,
                    created_at=created_at,
                    inquiry_char_count=inquiry_char_count,
                    started_ns=started_ns,
                    language=language,
                    routing=routing,
                    retrieved=retrieved,
                    escalation_required=escalation_required,
                    escalation_reason=escalation_reason,
                    retrieval_latency_ms=retrieval_latency_ms,
                    generation_latency_ms=generation_latency_ms,
                    generation_result=generation_result,
                    response=None,
                    error=exc,
                )
            )
            raise

        self._persist_trace(
            self._build_trace(
                trace_id=trace_id,
                created_at=created_at,
                inquiry_char_count=inquiry_char_count,
                started_ns=started_ns,
                language=language,
                routing=routing,
                retrieved=retrieved,
                escalation_required=escalation_required,
                escalation_reason=escalation_reason,
                retrieval_latency_ms=retrieval_latency_ms,
                generation_latency_ms=generation_latency_ms,
                generation_result=generation_result,
                response=response,
                error=None,
            )
        )
        return response

    def _build_trace(
        self,
        *,
        trace_id: str,
        created_at: datetime,
        inquiry_char_count: int,
        started_ns: int,
        language: object | None,
        routing: object | None,
        retrieved: list,
        escalation_required: bool | None,
        escalation_reason: str | None,
        retrieval_latency_ms: float | None,
        generation_latency_ms: float | None,
        generation_result: GenerationResult | None,
        response: MissionDeskResponse | None,
        error: Exception | None,
    ) -> InteractionTrace:
        return InteractionTrace(
            trace_id=trace_id,
            created_at=created_at,
            language=getattr(language, "value", None),
            intent=getattr(getattr(routing, "intent", None), "value", None),
            routing_confidence=getattr(routing, "confidence", None),
            escalation_required=escalation_required,
            escalation_reason=escalation_reason,
            retrieval_backend=self.settings.retrieval_backend,
            query_rewriting_enabled=self.settings.query_rewriting_enabled,
            reranking_enabled=self.settings.reranking_enabled,
            top_k=self.settings.top_k,
            retrieved_documents=[
                {
                    "rank": rank,
                    "document_id": item.document.document_id,
                    "chunk_id": item.document.chunk_id,
                    "score": item.score,
                }
                for rank, item in enumerate(retrieved, start=1)
            ],
            generation_mode=(
                generation_result.mode
                if generation_result
                else getattr(self.generator, "mode", None)
            ),
            generation_model=(
                generation_result.model
                if generation_result
                else getattr(self.generator, "model", None)
            ),
            generation_prompt_version=(
                generation_result.prompt_version
                if generation_result
                else getattr(self.generator, "prompt_version", DEFAULT_PROMPT_VERSION)
            ),
            response_citation_count=len(response.citations) if response else None,
            total_latency_ms=(perf_counter_ns() - started_ns) / 1_000_000,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=generation_latency_ms,
            input_tokens=generation_result.input_tokens if generation_result else None,
            output_tokens=generation_result.output_tokens if generation_result else None,
            total_tokens=generation_result.total_tokens if generation_result else None,
            estimated_generation_cost_usd=(
                generation_result.estimated_cost_usd if generation_result else None
            ),
            inquiry_char_count=inquiry_char_count,
            error_status="error" if error else "success",
            error_type=type(error).__name__ if error else None,
        )
