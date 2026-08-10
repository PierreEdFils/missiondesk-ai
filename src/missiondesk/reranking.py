"""Lightweight deterministic second-stage document reranking."""

from __future__ import annotations

import math
from collections import Counter

from .language import tokenize
from .models import RetrievedDocument


class LexicalReranker:
    """Rescore a first-stage pool with lexical, phrase, and exact-value features."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedDocument],
        top_k: int,
    ) -> list[RetrievedDocument]:
        if top_k < 1 or not query.strip() or not candidates:
            return []
        query_tokens = list(dict.fromkeys(tokenize(query)))
        if not query_tokens:
            return []
        document_tokens = [
            tokenize(f"{item.document.title} {item.document.title} {item.document.content}")
            for item in candidates
        ]
        frequencies = {
            token: sum(token in tokens for tokens in document_tokens)
            for token in query_tokens
        }
        query_bigrams = set(zip(query_tokens, query_tokens[1:]))
        exact_values = {token for token in query_tokens if token.isdigit()}
        rescored: list[RetrievedDocument] = []
        for item, tokens in zip(candidates, document_tokens, strict=True):
            counts = Counter(tokens)
            lexical = sum(
                math.log(1 + (len(candidates) + 1) / (frequencies[token] + 1))
                * (counts[token] / (counts[token] + 1.2))
                for token in query_tokens
                if counts[token]
            )
            doc_bigrams = set(zip(tokens, tokens[1:]))
            phrase_bonus = 0.35 * len(query_bigrams & doc_bigrams)
            exact_bonus = 0.75 * len(exact_values & set(tokens))
            score = lexical + phrase_bonus + exact_bonus
            rescored.append(RetrievedDocument(document=item.document, score=score))
        rescored.sort(key=lambda item: (-item.score, item.document.chunk_id))
        return rescored[:top_k]
