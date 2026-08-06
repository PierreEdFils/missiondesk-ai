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
                document_id=item["document_id"],
                chunk_id=item["chunk_id"],
                title=item["title"],
                language=Language(item["language"]),
                intent=Intent(item["route"]),
                content=item["text"],
                source_url=item["source_url"],
                source_type=item["source_type"],
                effective_date=item["effective_date"],
                last_updated=item["last_updated"],
                content_checksum=item["content_checksum"],
                paired_document_id=item["paired_document_id"],
                publication_status=item["publication_status"],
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
        candidates = [
            doc
            for doc in self.documents
            if doc.language == language
            and doc.intent == intent
            and doc.publication_status == "current"
        ]
        if not candidates:
            return []

        tokenized_docs = [
            tokenize(
                f"{doc.title} {doc.content}"
                if doc.chunk_id.endswith("::chunk-001")
                else doc.content
            )
            for doc in candidates
        ]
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

        ranked.sort(key=lambda item: (-item.score, item.document.chunk_id))
        distinct_documents: list[RetrievedDocument] = []
        seen_document_ids: set[str] = set()
        for item in ranked:
            if item.document.document_id in seen_document_ids:
                continue
            distinct_documents.append(item)
            seen_document_ids.add(item.document.document_id)
            if len(distinct_documents) == top_k:
                break
        return distinct_documents
