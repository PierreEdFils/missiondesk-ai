"""JSON knowledge-base loading and a dependency-free BM25 baseline."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from .language import tokenize
from .models import Intent, KnowledgeDocument, Language, RetrievedDocument


class KnowledgeRepository:
    def __init__(self, documents: list[KnowledgeDocument]):
        if not documents:
            raise ValueError("The knowledge base cannot be empty.")
        self.documents = documents

    @classmethod
    def from_json(cls, path: Path) -> "KnowledgeRepository":
        raw_documents = json.loads(path.read_text(encoding="utf-8"))
        documents = [
            KnowledgeDocument(
                id=item["id"],
                title=item["title"],
                language=Language(item["language"]),
                intent=Intent(item["intent"]),
                content=item["content"],
                source_url=item["source_url"],
            )
            for item in raw_documents
        ]
        return cls(documents)

    def search(
        self,
        query: str,
        language: Language,
        intent: Intent,
        top_k: int = 3,
    ) -> list[RetrievedDocument]:
        candidates = [doc for doc in self.documents if doc.language == language]
        if not candidates:
            return []

        tokenized_docs = [tokenize(f"{doc.title} {doc.content}") for doc in candidates]
        query_tokens = list(dict.fromkeys(tokenize(query)))
        average_length = sum(len(tokens) for tokens in tokenized_docs) / len(tokenized_docs)
        document_frequency = {
            token: sum(token in tokens for tokens in tokenized_docs)
            for token in query_tokens
        }

        ranked: list[RetrievedDocument] = []
        for doc, tokens in zip(candidates, tokenized_docs, strict=True):
            counts = Counter(tokens)
            score = 0.0
            for token in query_tokens:
                frequency = counts[token]
                if frequency == 0:
                    continue
                idf = math.log(
                    1
                    + (len(candidates) - document_frequency[token] + 0.5)
                    / (document_frequency[token] + 0.5)
                )
                denominator = frequency + 1.5 * (
                    1 - 0.75 + 0.75 * (len(tokens) / average_length)
                )
                score += idf * ((frequency * 2.5) / denominator)

            if doc.intent == intent:
                score += 1.5
            if score > 0:
                ranked.append(RetrievedDocument(document=doc, score=round(score, 4)))

        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:top_k]
