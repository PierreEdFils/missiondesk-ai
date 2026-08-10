"""End-to-end intake, routing, retrieval, and draft orchestration."""

from __future__ import annotations

from .config import Settings
from .knowledge import KnowledgeRepository, RetrievalRepository
from .language import detect_language
from .llm import DraftGenerator, build_generator
from .models import Citation, MissionDeskResponse
from .retrieval_pipeline import RetrievalPipeline
from .routing import route_inquiry


class MissionDeskService:
    def __init__(
        self,
        settings: Settings | None = None,
        repository: RetrievalRepository | None = None,
        generator: DraftGenerator | None = None,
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
            retrieval_backend=self.settings.retrieval_backend,
        )
