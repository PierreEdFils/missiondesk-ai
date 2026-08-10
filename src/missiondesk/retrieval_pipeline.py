"""Optional query rewriting and second-stage reranking around a retriever."""

from __future__ import annotations

from .knowledge import RetrievalRepository
from .models import Intent, Language, RetrievedDocument
from .reranking import LexicalReranker
from .rewriting import DeterministicQueryRewriter, QueryRewriter, is_same_language


class RetrievalPipeline:
    def __init__(
        self,
        repository: RetrievalRepository,
        *,
        rewrite_enabled: bool = False,
        rerank_enabled: bool = False,
        candidate_depth: int = 12,
        rewriter: QueryRewriter | None = None,
        reranker: LexicalReranker | None = None,
    ):
        self.repository = repository
        self.rewrite_enabled = rewrite_enabled
        self.rerank_enabled = rerank_enabled
        self.candidate_depth = max(2, candidate_depth)
        self.rewriter = rewriter or DeterministicQueryRewriter()
        self.reranker = reranker or LexicalReranker()

    def close(self) -> None:
        close = getattr(self.repository, "close", None)
        if close is not None:
            close()

    def search(
        self,
        query: str,
        language: Language,
        intent: Intent,
        top_k: int = 3,
    ) -> list[RetrievedDocument]:
        if top_k < 1:
            return []
        retrieval_query = query
        if self.rewrite_enabled:
            rewritten = self.rewriter.rewrite(query, language, intent)
            if not is_same_language(query, rewritten, language):
                raise RuntimeError(
                    "Query rewriting failed the language/meaning preservation guard."
                )
            retrieval_query = rewritten
        depth = max(self.candidate_depth, top_k * 4) if self.rerank_enabled else top_k
        candidates = self.repository.search(
            query=retrieval_query,
            language=language,
            intent=intent,
            top_k=depth,
        )
        if not self.rerank_enabled:
            return candidates[:top_k]
        return self.reranker.rerank(retrieval_query, candidates, top_k)
