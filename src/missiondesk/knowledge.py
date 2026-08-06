"""JSON knowledge-base loading and a dependency-free BM25 baseline."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Protocol

import duckdb

from .config import DEFAULT_KNOWLEDGE_JSON_PATH
from .language import tokenize
from .models import Intent, KnowledgeDocument, Language, RetrievedDocument


SQL_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class RetrievalRepository(Protocol):
    def search(
        self,
        query: str,
        language: Language,
        intent: Intent,
        top_k: int = 3,
    ) -> list[RetrievedDocument]: ...


def knowledge_document_from_record(item: dict[str, object]) -> KnowledgeDocument:
    """Convert stored JSON, DuckDB, or Qdrant payload metadata to a domain model."""
    return KnowledgeDocument(
        document_id=str(item["document_id"]),
        chunk_id=str(item["chunk_id"]),
        title=str(item["title"]),
        language=Language(str(item["language"])),
        intent=Intent(str(item["route"])),
        content=str(item["text"]),
        source_url=str(item["source_url"]),
        source_type=str(item["source_type"]),
        effective_date=str(item["effective_date"]),
        last_updated=str(item["last_updated"]),
        content_checksum=str(item["content_checksum"]),
        paired_document_id=(
            str(item["paired_document_id"])
            if item["paired_document_id"] is not None
            else None
        ),
        publication_status=str(item["publication_status"]),
    )


class KnowledgeRepository:
    def __init__(self, documents: list[KnowledgeDocument]):
        if not documents:
            raise ValueError("The knowledge base cannot be empty.")
        self.documents = documents

    @classmethod
    def from_json(cls, path: Path) -> "KnowledgeRepository":
        raw_documents = json.loads(path.read_text(encoding="utf-8"))
        return cls._from_records(raw_documents)

    @classmethod
    def from_duckdb(
        cls, path: Path, dataset: str = "missiondesk_data"
    ) -> "KnowledgeRepository":
        if not SQL_IDENTIFIER_PATTERN.fullmatch(dataset):
            raise ValueError("Dataset names must be valid SQL identifiers.")
        columns = (
            "document_id, chunk_id, title, language, route, text, source_url, "
            "source_type, effective_date, last_updated, content_checksum, "
            "paired_document_id, publication_status"
        )
        with duckdb.connect(str(path), read_only=True) as connection:
            cursor = connection.execute(
                f'SELECT {columns} FROM "{dataset}"."knowledge_chunks" '
                "ORDER BY chunk_id"
            )
            names = [item[0] for item in cursor.description]
            raw_documents = [
                dict(zip(names, row, strict=True)) for row in cursor.fetchall()
            ]
        return cls._from_records(raw_documents)

    @classmethod
    def from_path(
        cls,
        path: Path,
        *,
        dataset: str = "missiondesk_data",
        fallback_json_path: Path = DEFAULT_KNOWLEDGE_JSON_PATH,
    ) -> "KnowledgeRepository":
        """Load generated DuckDB data, falling back to committed JSON when absent."""
        if path.suffix.lower() == ".duckdb":
            if path.is_file():
                return cls.from_duckdb(path, dataset)
            return cls.from_json(fallback_json_path)
        return cls.from_json(path)

    @classmethod
    def _from_records(
        cls, raw_documents: list[dict[str, object]]
    ) -> "KnowledgeRepository":
        documents = [knowledge_document_from_record(item) for item in raw_documents]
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
