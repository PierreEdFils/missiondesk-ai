"""Idempotently prepare all state required by the Docker application stack."""

from __future__ import annotations

import json
from dataclasses import asdict

from .config import Settings
from .ingestion import ingest
from .observability import PostgresObservabilityStore
from .vector_index import build_vector_index


EXPECTED_DOCUMENT_COUNT = 30
EXPECTED_CHUNK_COUNT = 38


def bootstrap() -> dict[str, object]:
    """Prepare DuckDB, embedded Qdrant, and PostgreSQL in dependency order."""
    settings = Settings.from_env()
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is required for the full-stack bootstrap.")

    ingestion = ingest(database_path=settings.knowledge_base_path)
    if (
        ingestion.raw_document_count != EXPECTED_DOCUMENT_COUNT
        or ingestion.processed_chunk_count != EXPECTED_CHUNK_COUNT
    ):
        raise RuntimeError(
            "Corpus invariant failed: expected 30 source documents and 38 chunks."
        )

    vector = build_vector_index(
        database_path=settings.knowledge_base_path,
        qdrant_path=settings.qdrant_path,
        collection=settings.vector_collection,
        model_name=settings.embedding_model,
        cache_dir=settings.embedding_cache_dir,
    )
    if vector.qdrant_point_count != EXPECTED_CHUNK_COUNT:
        raise RuntimeError("Vector invariant failed: expected 38 Qdrant points.")

    PostgresObservabilityStore(settings.database_url).initialize_schema()
    return {
        "ingestion": asdict(ingestion),
        "vector_index": asdict(vector),
        "postgres_schema": "ready",
    }


def main() -> None:
    print(json.dumps(bootstrap(), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
