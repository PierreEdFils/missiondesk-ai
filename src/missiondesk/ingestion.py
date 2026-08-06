"""Load the validated MissionDesk corpus into a local DuckDB database with dlt."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Disable anonymous dlt telemetry before importing dlt. The repository-level
# .dlt/config.toml provides the same offline default for direct dlt commands.
os.environ.setdefault("RUNTIME__DLTHUB_TELEMETRY", "false")

import dlt
import duckdb
from dlt.common.configuration.container import Container
from dlt.common.configuration.specs.pluggable_run_context import PluggableRunContext
from dlt.common.runtime.run_context import RunContext

from .config import DEFAULT_KNOWLEDGE_DATABASE_PATH, PROJECT_ROOT
from .corpus import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    DEFAULT_RAW_PATH,
    _read_json,
    build_chunks,
    validate_source_documents,
)


DEFAULT_PIPELINES_DIR = PROJECT_ROOT / "data" / "runtime" / "dlt_pipelines"
DEFAULT_DATASET = "missiondesk_data"
PIPELINE_NAME = "missiondesk_ingestion"
IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class IngestionReport:
    input_path: str
    database_path: str
    pipeline_name: str
    dataset_name: str
    raw_document_count: int
    processed_chunk_count: int
    distinct_document_id_count: int
    distinct_chunk_id_count: int
    language_counts: dict[str, int]
    route_counts: dict[str, int]
    ordered_corpus_checksum: str
    dlt_load_status: str
    dlt_load_ids: list[str]
    mode: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True)


def ordered_corpus_checksum(chunks: list[dict[str, Any]]) -> str:
    """Hash the canonical ordered JSON representation used by the committed corpus."""
    payload = (json.dumps(chunks, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_identifier(value: str, label: str) -> str:
    if not IDENTIFIER_PATTERN.fullmatch(value):
        raise ValueError(f"{label} must be a valid SQL identifier: {value!r}")
    return value


def _validate_rebuild_paths(database: Path, pipelines_dir: Path) -> tuple[Path, Path]:
    database = database.resolve()
    pipelines_dir = pipelines_dir.resolve()
    if database.suffix.lower() != ".duckdb":
        raise ValueError("Rebuild database paths must end in .duckdb.")
    if database == Path(database.anchor) or pipelines_dir == Path(pipelines_dir.anchor):
        raise ValueError("Rebuild paths cannot be filesystem roots.")
    pipeline_state = (pipelines_dir / PIPELINE_NAME).resolve()
    if not pipeline_state.is_relative_to(pipelines_dir) or pipeline_state == pipelines_dir:
        raise ValueError("The dlt pipeline state path is outside its configured directory.")
    return database, pipeline_state


def _database_is_generated_destination(database: Path, dataset: str) -> bool:
    if not database.exists():
        return True
    try:
        with duckdb.connect(str(database), read_only=True) as connection:
            user_tables = connection.execute(
                "SELECT table_schema, table_name FROM information_schema.tables "
                "WHERE table_schema NOT IN ('information_schema', 'pg_catalog')"
            ).fetchall()
    except duckdb.Error:
        return False
    if not user_tables:
        return True
    names = set(user_tables)
    return {
        (dataset, "source_documents"),
        (dataset, "knowledge_chunks"),
    }.issubset(names)


def _rebuild_destination(database: Path, pipelines_dir: Path, dataset: str) -> None:
    database, pipeline_state = _validate_rebuild_paths(database, pipelines_dir)
    if not _database_is_generated_destination(database, dataset):
        raise ValueError(
            f"Refusing to rebuild unrelated or unreadable DuckDB database: {database}"
        )
    if database.exists():
        database.unlink()
    wal_path = Path(f"{database}.wal")
    if wal_path.exists():
        wal_path.unlink()
    if pipeline_state.exists():
        shutil.rmtree(pipeline_state)


def _query_counts(database: Path, dataset: str) -> tuple[int, int, int, int]:
    with duckdb.connect(str(database), read_only=True) as connection:
        source_total, source_distinct = connection.execute(
            f'SELECT count(*), count(DISTINCT document_id) '
            f'FROM "{dataset}"."source_documents"'
        ).fetchone()
        chunk_total, chunk_distinct = connection.execute(
            f'SELECT count(*), count(DISTINCT chunk_id) '
            f'FROM "{dataset}"."knowledge_chunks"'
        ).fetchone()
    return source_total, source_distinct, chunk_total, chunk_distinct


def _configure_local_dlt_context(pipelines_dir: Path) -> None:
    """Keep all dlt configuration and state inside the configured local runtime."""
    global_dir = pipelines_dir.parent / "dlt_global"
    global_dir.mkdir(parents=True, exist_ok=True)
    context = RunContext(str(PROJECT_ROOT))
    context._global_dir = str(global_dir)
    Container()[PluggableRunContext] = PluggableRunContext(context)


def ingest(
    input_path: Path = DEFAULT_RAW_PATH,
    database_path: Path = DEFAULT_KNOWLEDGE_DATABASE_PATH,
    pipelines_dir: Path = DEFAULT_PIPELINES_DIR,
    dataset: str = DEFAULT_DATASET,
    *,
    rebuild: bool = False,
) -> IngestionReport:
    """Validate, deterministically chunk, and load the corpus through dlt."""
    dataset = _validate_identifier(dataset, "dataset")
    input_path = input_path.resolve()
    database_path = database_path.resolve()
    pipelines_dir = pipelines_dir.resolve()

    # Finish all validation and deterministic transformation before touching dlt
    # state or the destination, preventing partial application-data loads.
    documents = _read_json(input_path)
    validate_source_documents(documents)
    chunks = build_chunks(documents, DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP)
    checksum = ordered_corpus_checksum(chunks)

    if rebuild:
        _rebuild_destination(database_path, pipelines_dir, dataset)

    database_path.parent.mkdir(parents=True, exist_ok=True)
    pipelines_dir.mkdir(parents=True, exist_ok=True)
    _configure_local_dlt_context(pipelines_dir)
    destination = dlt.destinations.duckdb(credentials=str(database_path))
    pipeline = dlt.pipeline(
        pipeline_name=PIPELINE_NAME,
        destination=destination,
        dataset_name=dataset,
        pipelines_dir=str(pipelines_dir),
    )
    source_documents = dlt.resource(
        documents,
        name="source_documents",
        primary_key="document_id",
        write_disposition="merge",
    )
    knowledge_chunks = dlt.resource(
        chunks,
        name="knowledge_chunks",
        primary_key="chunk_id",
        write_disposition="merge",
    )
    load_info = pipeline.run([source_documents, knowledge_chunks])
    if load_info.has_failed_jobs:
        raise RuntimeError(str(load_info))

    source_total, source_distinct, chunk_total, chunk_distinct = _query_counts(
        database_path, dataset
    )
    language_counts = Counter(item["language"] for item in documents)
    route_counts = Counter(item["route"] for item in documents)
    return IngestionReport(
        input_path=str(input_path),
        database_path=str(database_path),
        pipeline_name=PIPELINE_NAME,
        dataset_name=dataset,
        raw_document_count=source_total,
        processed_chunk_count=chunk_total,
        distinct_document_id_count=source_distinct,
        distinct_chunk_id_count=chunk_distinct,
        language_counts=dict(sorted(language_counts.items())),
        route_counts=dict(sorted(route_counts.items())),
        ordered_corpus_checksum=checksum,
        dlt_load_status="completed",
        dlt_load_ids=list(load_info.loads_ids),
        mode="rebuild" if rebuild else "merge",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_RAW_PATH,
        help="Raw source-document JSON path (default: data/raw/source_documents.json).",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=DEFAULT_KNOWLEDGE_DATABASE_PATH,
        help="DuckDB destination path (default: data/runtime/missiondesk.duckdb).",
    )
    parser.add_argument(
        "--pipelines-dir",
        type=Path,
        default=DEFAULT_PIPELINES_DIR,
        help="Repository-local dlt state directory (default: data/runtime/dlt_pipelines).",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help="DuckDB dataset/schema name (default: missiondesk_data).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Explicitly remove this generated destination and rebuild it from source.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = ingest(
        input_path=args.input,
        database_path=args.database,
        pipelines_dir=args.pipelines_dir,
        dataset=args.dataset,
        rebuild=args.rebuild,
    )
    print(report.to_json())


if __name__ == "__main__":
    main()
