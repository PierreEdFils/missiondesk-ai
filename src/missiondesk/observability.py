"""Privacy-preserving PostgreSQL persistence for traces and explicit feedback."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Protocol
from uuid import uuid4

from .config import Settings


VALID_FEEDBACK_RATINGS = frozenset({"positive", "negative"})

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS interaction_traces (
    trace_id UUID PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL,
    language VARCHAR(2),
    intent VARCHAR(64),
    routing_confidence DOUBLE PRECISION,
    escalation_required BOOLEAN,
    escalation_reason TEXT,
    retrieval_backend VARCHAR(32),
    query_rewriting_enabled BOOLEAN NOT NULL,
    reranking_enabled BOOLEAN NOT NULL,
    top_k INTEGER NOT NULL CHECK (top_k > 0),
    retrieved_documents JSONB NOT NULL DEFAULT '[]'::jsonb,
    generation_mode VARCHAR(16),
    generation_model VARCHAR(128),
    generation_prompt_version VARCHAR(32),
    response_citation_count INTEGER CHECK (response_citation_count >= 0),
    total_latency_ms DOUBLE PRECISION NOT NULL CHECK (total_latency_ms >= 0),
    retrieval_latency_ms DOUBLE PRECISION CHECK (retrieval_latency_ms >= 0),
    generation_latency_ms DOUBLE PRECISION CHECK (generation_latency_ms >= 0),
    input_tokens INTEGER CHECK (input_tokens >= 0),
    output_tokens INTEGER CHECK (output_tokens >= 0),
    total_tokens INTEGER CHECK (total_tokens >= 0),
    estimated_generation_cost_usd NUMERIC(14, 8),
    inquiry_char_count INTEGER NOT NULL CHECK (inquiry_char_count >= 0),
    error_status VARCHAR(16) NOT NULL CHECK (error_status IN ('success', 'error')),
    error_type VARCHAR(128)
);

CREATE TABLE IF NOT EXISTS user_feedback (
    feedback_id UUID PRIMARY KEY,
    trace_id UUID NOT NULL REFERENCES interaction_traces(trace_id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL,
    rating VARCHAR(16) NOT NULL CHECK (rating IN ('positive', 'negative')),
    UNIQUE (trace_id)
);

CREATE INDEX IF NOT EXISTS interaction_traces_created_at_idx
    ON interaction_traces (created_at DESC);
CREATE INDEX IF NOT EXISTS user_feedback_created_at_idx
    ON user_feedback (created_at DESC);
"""


@dataclass(frozen=True, slots=True)
class InteractionTrace:
    """Structured telemetry only; deliberately excludes inquiry and prompt text."""

    trace_id: str
    created_at: datetime
    language: str | None
    intent: str | None
    routing_confidence: float | None
    escalation_required: bool | None
    escalation_reason: str | None
    retrieval_backend: str
    query_rewriting_enabled: bool
    reranking_enabled: bool
    top_k: int
    retrieved_documents: list[dict[str, object]]
    generation_mode: str | None
    generation_model: str | None
    generation_prompt_version: str | None
    response_citation_count: int | None
    total_latency_ms: float
    retrieval_latency_ms: float | None
    generation_latency_ms: float | None
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    estimated_generation_cost_usd: float | None
    inquiry_char_count: int
    error_status: str
    error_type: str | None

    def to_safe_dict(self) -> dict[str, object]:
        """Return the complete persistence payload, which contains no raw inquiry or secrets."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class UserFeedback:
    feedback_id: str
    trace_id: str
    created_at: datetime
    rating: str


class ObservabilityStore(Protocol):
    def save_trace(self, trace: InteractionTrace) -> None: ...

    def save_feedback(self, feedback: UserFeedback) -> bool: ...

    def close(self) -> None: ...


class NullObservabilityStore:
    """No-op store used when monitoring is disabled or unconfigured."""

    def save_trace(self, trace: InteractionTrace) -> None:
        return None

    def save_feedback(self, feedback: UserFeedback) -> bool:
        return False

    def close(self) -> None:
        return None


class PostgresObservabilityStore:
    """Small psycopg adapter that opens short-lived transactional connections."""

    def __init__(
        self,
        database_url: str,
        connection_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.database_url = database_url
        self.connection_factory = connection_factory

    def _connect(self) -> Any:
        if self.connection_factory is not None:
            return self.connection_factory(self.database_url)
        import psycopg

        return psycopg.connect(self.database_url, connect_timeout=3)

    def initialize_schema(self) -> None:
        with self._connect() as connection:
            connection.execute(SCHEMA_SQL)

    def save_trace(self, trace: InteractionTrace) -> None:
        from psycopg.types.json import Jsonb

        payload = trace.to_safe_dict()
        payload["retrieved_documents"] = Jsonb(payload["retrieved_documents"])
        columns = tuple(payload)
        placeholders = ", ".join(f"%({column})s" for column in columns)
        sql = (
            f"INSERT INTO interaction_traces ({', '.join(columns)}) "
            f"VALUES ({placeholders})"
        )
        with self._connect() as connection:
            connection.execute(sql, payload)

    def save_feedback(self, feedback: UserFeedback) -> bool:
        payload = asdict(feedback)
        sql = """
            INSERT INTO user_feedback (feedback_id, trace_id, created_at, rating)
            VALUES (%(feedback_id)s, %(trace_id)s, %(created_at)s, %(rating)s)
            ON CONFLICT (trace_id) DO NOTHING
            RETURNING feedback_id
        """
        with self._connect() as connection:
            cursor = connection.execute(sql, payload)
            return cursor.fetchone() is not None

    def close(self) -> None:
        return None


def build_observability_store(settings: Settings) -> ObservabilityStore:
    if not settings.monitoring_enabled or not settings.database_url:
        return NullObservabilityStore()
    return PostgresObservabilityStore(settings.database_url)


def new_feedback(trace_id: str, rating: str) -> UserFeedback:
    normalized = rating.strip().lower()
    if normalized not in VALID_FEEDBACK_RATINGS:
        raise ValueError("Feedback rating must be 'positive' or 'negative'.")
    return UserFeedback(
        feedback_id=str(uuid4()),
        trace_id=trace_id,
        created_at=datetime.now(timezone.utc),
        rating=normalized,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize MissionDesk monitoring tables.")
    parser.parse_args()
    settings = Settings.from_env()
    if not settings.database_url:
        raise SystemExit("DATABASE_URL is required to initialize monitoring tables.")
    PostgresObservabilityStore(settings.database_url).initialize_schema()
    print("MissionDesk PostgreSQL monitoring schema is ready.")


if __name__ == "__main__":
    main()
