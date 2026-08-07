"""Bilingual hybrid retrieval combining BM25 and dense-vector search via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .models import RetrievedDocument

if TYPE_CHECKING:
    from .knowledge import KnowledgeRepository
    from .models import Intent, Language
    from .vector_retrieval import VectorKnowledgeRepository


class HybridKnowledgeRepository:
    """Combines BM25 lexical search and dense-vector search using Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        lexical_repository: KnowledgeRepository,
        vector_repository: VectorKnowledgeRepository,
    ):
        self.lexical_repository = lexical_repository
        self.vector_repository = vector_repository

    def close(self) -> None:
        """Close Qdrant and any other open resources in the underlying repositories."""
        close_lexical = getattr(self.lexical_repository, "close", None)
        if close_lexical is not None:
            close_lexical()
        close_vector = getattr(self.vector_repository, "close", None)
        if close_vector is not None:
            close_vector()

    def search(
        self,
        query: str,
        language: Language,
        intent: Intent,
        top_k: int = 3,
    ) -> list[RetrievedDocument]:
        """Perform lexical and vector search, fuse results using RRF, and return top_k."""
        if top_k < 1:
            return []

        # Use a candidate depth of max(32, top_k * 8) to ensure a sufficiently deep
        # pool of documents for rank fusion. This matches the candidate pool size
        # queried internally by the vector search backend's Qdrant points scroll.
        depth = max(32, top_k * 8)

        lexical_results = self.lexical_repository.search(
            query=query,
            language=language,
            intent=intent,
            top_k=depth,
        )
        vector_results = self.vector_repository.search(
            query=query,
            language=language,
            intent=intent,
            top_k=depth,
        )

        rrf_scores: dict[str, float] = {}
        best_retrieved: dict[str, tuple[RetrievedDocument, int]] = {}

        # Process lexical results
        for index, item in enumerate(lexical_results):
            doc_id = item.document.document_id
            rank = index + 1
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (60.0 + rank))
            best_retrieved[doc_id] = (item, rank)

        # Process vector results
        for index, item in enumerate(vector_results):
            doc_id = item.document.document_id
            rank = index + 1
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (60.0 + rank))
            
            # If the document was not in lexical results, or vector retrieval gave it
            # a higher rank (smaller rank number), keep the vector chunk representation.
            if doc_id not in best_retrieved or rank < best_retrieved[doc_id][1]:
                best_retrieved[doc_id] = (item, rank)

        # Build fused documents list
        fused: list[RetrievedDocument] = []

        for doc_id, rrf_score in rrf_scores.items():
            original_item, _ = best_retrieved[doc_id]

            fused.append(
                RetrievedDocument(
                    document=original_item.document,
                    score=rrf_score,
                )
            )

        # Sort primarily by RRF score descending,
        # breaking ties deterministically by chunk_id ascending.
        fused.sort(
            key=lambda item: (-item.score, item.document.chunk_id)
        )

        return fused[:top_k]
