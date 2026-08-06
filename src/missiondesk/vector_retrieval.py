"""Filtered dense-vector retrieval from an embedded local Qdrant collection."""

from __future__ import annotations

from pathlib import Path

from qdrant_client import QdrantClient, models

from .knowledge import knowledge_document_from_record
from .models import Intent, Language, RetrievedDocument
from .vector_index import (
    DISTANCE_NAME,
    EXPECTED_CHUNK_COUNT,
    EXPECTED_CORPUS_CHECKSUM,
    VECTOR_DIMENSION,
    DenseEmbedder,
    FastEmbedEmbedder,
    _validate_collection_name,
)


class VectorKnowledgeRepository:
    def __init__(
        self,
        qdrant_path: Path,
        collection: str,
        model_name: str,
        cache_dir: Path,
        *,
        embedder: DenseEmbedder | None = None,
    ):
        collection = _validate_collection_name(collection)
        qdrant_path = qdrant_path.resolve()
        if not qdrant_path.is_dir():
            raise RuntimeError(
                f"Vector retrieval was selected, but local Qdrant storage is missing at "
                f"{qdrant_path}. Run 'python -m missiondesk.vector_index --rebuild'."
            )
        self.client = QdrantClient(path=str(qdrant_path))
        self.collection = collection
        try:
            if not self.client.collection_exists(collection):
                raise RuntimeError(
                    f"Vector retrieval was selected, but collection {collection!r} is missing. "
                    "Run 'python -m missiondesk.vector_index --rebuild'."
                )
            info = self.client.get_collection(collection)
            vectors = info.config.params.vectors
            metadata = info.config.metadata or {}
            valid_vectors = (
                isinstance(vectors, models.VectorParams)
                and vectors.size == VECTOR_DIMENSION
                and vectors.distance == models.Distance.COSINE
            )
            valid_metadata = (
                metadata.get("missiondesk_index") is True
                and metadata.get("embedding_model") == model_name
                and metadata.get("vector_dimension") == VECTOR_DIMENSION
                and metadata.get("distance_metric") == DISTANCE_NAME
                and metadata.get("corpus_checksum") == EXPECTED_CORPUS_CHECKSUM
            )
            if not valid_vectors or not valid_metadata:
                raise RuntimeError(
                    f"Vector collection {collection!r} is incompatible with the configured "
                    "MissionDesk model. Run 'python -m missiondesk.vector_index --rebuild'."
                )
            point_count = self.client.count(collection, exact=True).count
            if point_count != EXPECTED_CHUNK_COUNT:
                raise RuntimeError(
                    f"Vector collection {collection!r} has {point_count} points instead of "
                    f"{EXPECTED_CHUNK_COUNT}. Run "
                    "'python -m missiondesk.vector_index --rebuild'."
                )
            self.corpus_checksum = str(metadata["corpus_checksum"])
            self.embedder = embedder or FastEmbedEmbedder(model_name, cache_dir.resolve())
            if (
                self.embedder.model_name != model_name
                or self.embedder.dimension != VECTOR_DIMENSION
            ):
                raise RuntimeError("The query embedder does not match the indexed collection.")
        except Exception:
            self.client.close()
            raise

    def close(self) -> None:
        self.client.close()

    def search(
        self,
        query: str,
        language: Language,
        intent: Intent,
        top_k: int = 3,
    ) -> list[RetrievedDocument]:
        if top_k < 1:
            return []
        query_vector = self.embedder.embed_query(query)
        result = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="language", match=models.MatchValue(value=language.value)
                    ),
                    models.FieldCondition(
                        key="route", match=models.MatchValue(value=intent.value)
                    ),
                    models.FieldCondition(
                        key="publication_status",
                        match=models.MatchValue(value="current"),
                    ),
                ]
            ),
            limit=max(32, top_k * 8),
            with_payload=True,
            with_vectors=False,
        )
        ranked: list[RetrievedDocument] = []
        for point in result.points:
            payload = dict(point.payload or {})
            if payload.get("corpus_checksum") != self.corpus_checksum:
                raise RuntimeError(
                    "The vector collection contains payloads from an incompatible corpus. "
                    "Run 'python -m missiondesk.vector_index --rebuild'."
                )
            ranked.append(
                RetrievedDocument(
                    document=knowledge_document_from_record(payload),
                    score=float(point.score),
                )
            )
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
