"""Build a deterministic dense-vector index from MissionDesk's DuckDB chunks."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

import duckdb
from qdrant_client import QdrantClient, models

from .config import (
    DEFAULT_EMBEDDING_CACHE_PATH,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_KNOWLEDGE_DATABASE_PATH,
    DEFAULT_QDRANT_PATH,
    DEFAULT_VECTOR_COLLECTION,
)
from .ingestion import DEFAULT_DATASET, ordered_corpus_checksum


VECTOR_DIMENSION = 384
DISTANCE_NAME = "cosine"
EXPECTED_CHUNK_COUNT = 38
EXPECTED_CORPUS_CHECKSUM = (
    "cd16fd09913c304bd5dc7ecc893d238e28cf6e30699e455c4e1e2bde6d9b1e9f"
)
CHUNK_TABLE = "knowledge_chunks"
COLLECTION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
SQL_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PAYLOAD_FIELDS = (
    "document_id",
    "chunk_id",
    "language",
    "route",
    "title",
    "text",
    "source_url",
    "source_type",
    "effective_date",
    "last_updated",
    "content_checksum",
    "paired_document_id",
    "publication_status",
)


class DenseEmbedder(Protocol):
    model_name: str
    dimension: int
    cache_was_present: bool | None

    def embed_documents(
        self, texts: Sequence[str], batch_size: int
    ) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """Local ONNX inference adapter for the pinned FastEmbed package."""

    def __init__(self, model_name: str, cache_dir: Path):
        from fastembed import TextEmbedding

        supported = {
            item["model"]: item for item in TextEmbedding.list_supported_models()
        }
        configuration = supported.get(model_name)
        if configuration is None:
            raise ValueError(
                f"Embedding model {model_name!r} is not supported by this FastEmbed version."
            )
        dimension = int(configuration["dim"])
        if model_name == DEFAULT_EMBEDDING_MODEL and dimension != VECTOR_DIMENSION:
            raise ValueError(
                f"The configured MissionDesk model must have dimension {VECTOR_DIMENSION}, "
                f"but FastEmbed reports {dimension}."
            )
        self.model_name = model_name
        self.dimension = dimension
        self.cache_was_present = model_cache_is_present(cache_dir, model_name)
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))

    def embed_documents(
        self, texts: Sequence[str], batch_size: int
    ) -> list[list[float]]:
        return [
            vector.tolist()
            for vector in self._model.embed(texts, batch_size=batch_size)
        ]

    def embed_query(self, text: str) -> list[float]:
        return next(self._model.query_embed(text)).tolist()


@dataclass(frozen=True)
class VectorIndexReport:
    duckdb_source_path: str
    dataset_and_table: str
    qdrant_path: str
    collection_name: str
    embedding_model: str
    model_dimension: int
    distance_metric: str
    source_chunk_count: int
    distinct_chunk_id_count: int
    qdrant_point_count: int
    distinct_document_count: int
    language_counts: dict[str, int]
    route_counts: dict[str, int]
    corpus_checksum: str
    ordered_point_payload_checksum: str
    mode: str
    model_cache_was_present: bool | None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True)


def stable_point_id(chunk_id: str) -> str:
    """Map a stable chunk ID to the same Qdrant UUID on every run."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"missiondesk:{chunk_id}"))


def embedding_text(record: dict[str, Any]) -> str:
    """Use one documented representation for every indexed chunk."""
    return f"{record['title']}\n{record['text']}"


def model_cache_is_present(cache_dir: Path, model_name: str) -> bool:
    if not cache_dir.is_dir():
        return False
    model_token = model_name.rsplit("/", 1)[-1].lower()
    return any(
        path.name.endswith(".onnx")
        and model_token in "/".join(part.lower() for part in path.parts)
        for path in cache_dir.rglob("*.onnx")
    )


def _validate_collection_name(collection: str) -> str:
    if not COLLECTION_PATTERN.fullmatch(collection):
        raise ValueError(
            "Collection names must start with an alphanumeric character and contain only "
            "letters, numbers, dots, underscores, or hyphens."
        )
    return collection


def _validate_storage_path(path: Path) -> Path:
    resolved = path.resolve()
    if resolved == Path(resolved.anchor):
        raise ValueError("Qdrant storage cannot be a filesystem root.")
    if resolved.exists() and not resolved.is_dir():
        raise ValueError(f"Qdrant storage path is not a directory: {resolved}")
    return resolved


def _load_chunks(database_path: Path, dataset: str) -> list[dict[str, Any]]:
    if not SQL_IDENTIFIER_PATTERN.fullmatch(dataset):
        raise ValueError("Dataset names must be valid SQL identifiers.")
    database_path = database_path.resolve()
    if not database_path.is_file():
        raise FileNotFoundError(
            f"DuckDB destination is missing: {database_path}. Run "
            "'python -m missiondesk.ingestion' before building the vector index."
        )
    columns = ", ".join(PAYLOAD_FIELDS)
    try:
        with duckdb.connect(str(database_path), read_only=True) as connection:
            cursor = connection.execute(
                f'SELECT {columns} FROM "{dataset}"."{CHUNK_TABLE}" ORDER BY chunk_id'
            )
            names = [item[0] for item in cursor.description]
            return [
                {
                    key: None if value is None else str(value)
                    for key, value in zip(names, row, strict=True)
                }
                for row in cursor.fetchall()
            ]
    except duckdb.Error as exc:
        raise RuntimeError(
            f"Could not read {dataset}.{CHUNK_TABLE} from {database_path}. Run "
            "'python -m missiondesk.ingestion' first."
        ) from exc


def _index_metadata(model_name: str, dimension: int, checksum: str) -> dict[str, Any]:
    return {
        "missiondesk_index": True,
        "embedding_model": model_name,
        "vector_dimension": dimension,
        "distance_metric": DISTANCE_NAME,
        "corpus_checksum": checksum,
    }


def _collection_mismatches(
    client: QdrantClient,
    collection: str,
    expected_metadata: dict[str, Any],
) -> list[str]:
    info = client.get_collection(collection)
    vectors = info.config.params.vectors
    mismatches: list[str] = []
    if not isinstance(vectors, models.VectorParams):
        mismatches.append("named or missing vector configuration")
    else:
        if vectors.size != expected_metadata["vector_dimension"]:
            mismatches.append(f"dimension {vectors.size}")
        if vectors.distance != models.Distance.COSINE:
            mismatches.append(f"distance {vectors.distance.value}")
    metadata = info.config.metadata or {}
    for key in (
        "missiondesk_index",
        "embedding_model",
        "vector_dimension",
        "distance_metric",
        "corpus_checksum",
    ):
        if metadata.get(key) != expected_metadata[key]:
            mismatches.append(f"{key}={metadata.get(key)!r}")
    return mismatches


def _all_points(client: QdrantClient, collection: str) -> list[models.Record]:
    points: list[models.Record] = []
    offset: int | str | uuid.UUID | None = None
    while True:
        batch, offset = client.scroll(
            collection_name=collection,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(batch)
        if offset is None:
            return points


def ordered_point_payload_checksum(points: Iterable[models.Record]) -> str:
    logical = [
        {"point_id": str(point.id), "payload": point.payload or {}}
        for point in points
    ]
    logical.sort(
        key=lambda item: (
            str(item["payload"].get("chunk_id", "")),
            item["point_id"],
        )
    )
    canonical = json.dumps(
        logical, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_vector_index(
    database_path: Path = DEFAULT_KNOWLEDGE_DATABASE_PATH,
    dataset: str = DEFAULT_DATASET,
    qdrant_path: Path = DEFAULT_QDRANT_PATH,
    collection: str = DEFAULT_VECTOR_COLLECTION,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    cache_dir: Path = DEFAULT_EMBEDDING_CACHE_PATH,
    batch_size: int = 32,
    *,
    rebuild: bool = False,
    embedder: DenseEmbedder | None = None,
) -> VectorIndexReport:
    """Upsert one deterministic Qdrant point for every DuckDB knowledge chunk."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    collection = _validate_collection_name(collection)
    qdrant_path = _validate_storage_path(qdrant_path)
    database_path = database_path.resolve()
    cache_dir = cache_dir.resolve()
    records = _load_chunks(database_path, dataset)
    if not records:
        raise ValueError(f"{dataset}.{CHUNK_TABLE} contains no chunks.")
    distinct_chunk_ids = {str(item["chunk_id"]) for item in records}
    if len(distinct_chunk_ids) != len(records):
        raise ValueError("DuckDB contains duplicate chunk IDs; rerun ingestion with --rebuild.")
    corpus_checksum = ordered_corpus_checksum(records)

    active_embedder = embedder or FastEmbedEmbedder(model_name, cache_dir)
    if active_embedder.model_name != model_name:
        raise ValueError("The injected embedder model does not match the configured model.")
    expected_metadata = _index_metadata(
        model_name, active_embedder.dimension, corpus_checksum
    )

    qdrant_path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(qdrant_path))
    try:
        exists = client.collection_exists(collection)
        if exists and rebuild:
            client.delete_collection(collection)
            exists = False
        elif exists:
            mismatches = _collection_mismatches(client, collection, expected_metadata)
            if mismatches:
                raise RuntimeError(
                    f"Collection {collection!r} is incompatible ({'; '.join(mismatches)}). "
                    "Run the vector-index command with --rebuild to recreate only this collection."
                )

        texts = [embedding_text(record) for record in records]
        vectors = active_embedder.embed_documents(texts, batch_size)
        if len(vectors) != len(records) or any(
            len(vector) != active_embedder.dimension for vector in vectors
        ):
            raise RuntimeError("The embedder returned an unexpected vector count or dimension.")

        if not exists:
            client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(
                    size=active_embedder.dimension,
                    distance=models.Distance.COSINE,
                ),
                metadata=expected_metadata,
            )

        points = [
            models.PointStruct(
                id=stable_point_id(str(record["chunk_id"])),
                vector=vector,
                payload={**record, **expected_metadata},
            )
            for record, vector in zip(records, vectors, strict=True)
        ]
        for start in range(0, len(points), batch_size):
            client.upsert(
                collection_name=collection,
                points=points[start : start + batch_size],
                wait=True,
            )

        stored_points = _all_points(client, collection)
        stored_chunk_ids = {
            str((point.payload or {}).get("chunk_id")) for point in stored_points
        }
        if len(stored_points) != len(records) or len(stored_chunk_ids) != len(records):
            raise RuntimeError(
                "The collection does not contain exactly one point per source chunk; "
                "run again with --rebuild."
            )

        return VectorIndexReport(
            duckdb_source_path=str(database_path),
            dataset_and_table=f"{dataset}.{CHUNK_TABLE}",
            qdrant_path=str(qdrant_path),
            collection_name=collection,
            embedding_model=model_name,
            model_dimension=active_embedder.dimension,
            distance_metric=DISTANCE_NAME,
            source_chunk_count=len(records),
            distinct_chunk_id_count=len(distinct_chunk_ids),
            qdrant_point_count=client.count(collection, exact=True).count,
            distinct_document_count=len({str(item["document_id"]) for item in records}),
            language_counts=dict(
                sorted(Counter(str(item["language"]) for item in records).items())
            ),
            route_counts=dict(
                sorted(Counter(str(item["route"]) for item in records).items())
            ),
            corpus_checksum=corpus_checksum,
            ordered_point_payload_checksum=ordered_point_payload_checksum(stored_points),
            mode="rebuild" if rebuild else "normal_upsert",
            model_cache_was_present=active_embedder.cache_was_present,
        )
    finally:
        client.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_KNOWLEDGE_DATABASE_PATH)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--qdrant-path", type=Path, default=DEFAULT_QDRANT_PATH)
    parser.add_argument("--collection", default=DEFAULT_VECTOR_COLLECTION)
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_EMBEDDING_CACHE_PATH)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and recreate only the configured Qdrant collection.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = build_vector_index(
        database_path=args.database,
        dataset=args.dataset,
        qdrant_path=args.qdrant_path,
        collection=args.collection,
        model_name=args.model,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
        rebuild=args.rebuild,
    )
    print(report.to_json())


if __name__ == "__main__":
    main()
