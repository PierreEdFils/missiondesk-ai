"""Read and summarize privacy-safe MissionDesk monitoring telemetry."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import floor
from typing import Any


TIME_WINDOWS = {
    "Last 24 hours": timedelta(hours=24),
    "Last 7 days": timedelta(days=7),
    "Last 30 days": timedelta(days=30),
    "All available data": None,
}
FILTER_FIELDS = {
    "language": "t.language",
    "route": "t.intent",
    "generation_mode": "t.generation_mode",
    "retrieval_backend": "t.retrieval_backend",
}


class MonitoringUnavailableError(RuntimeError):
    """Safe dashboard-facing error that never includes connection details."""


@dataclass(frozen=True, slots=True)
class TraceRecord:
    trace_id: str
    created_at: datetime
    language: str | None
    route: str | None
    escalation_required: bool | None
    escalation_reason: str | None
    retrieval_backend: str | None
    generation_mode: str | None
    total_latency_ms: float
    retrieval_latency_ms: float | None
    generation_latency_ms: float | None
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    estimated_generation_cost_usd: float | None
    error_status: str
    error_type: str | None
    feedback_rating: str | None


@dataclass(frozen=True, slots=True)
class DashboardSummary:
    total_requests: int
    escalation_rate: float | None
    positive_feedback_rate: float | None
    median_total_latency_ms: float | None
    feedback_count: int
    feedback_coverage: float | None
    error_rate: float | None
    total_tokens: int | None
    estimated_cost_usd: float | None


SELECT_TRACES_SQL = """
SELECT
    t.trace_id, t.created_at, t.language, t.intent AS route,
    t.escalation_required, t.escalation_reason, t.retrieval_backend,
    t.generation_mode, t.total_latency_ms, t.retrieval_latency_ms,
    t.generation_latency_ms, t.input_tokens, t.output_tokens, t.total_tokens,
    t.estimated_generation_cost_usd, t.error_status, t.error_type,
    f.rating AS feedback_rating
FROM interaction_traces AS t
LEFT JOIN user_feedback AS f ON f.trace_id = t.trace_id
"""


def window_start(label: str, now: datetime | None = None) -> datetime | None:
    if label not in TIME_WINDOWS:
        raise ValueError(f"Unknown monitoring time window: {label}")
    duration = TIME_WINDOWS[label]
    if duration is None:
        return None
    current = now or datetime.now(timezone.utc)
    return current - duration


class PostgresMonitoringRepository:
    """Load the dashboard's complete filtered dataset in one database roundtrip."""

    def __init__(
        self,
        database_url: str,
        connection_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self._database_url = database_url
        self._connection_factory = connection_factory

    def _connect(self) -> Any:
        if self._connection_factory is not None:
            return self._connection_factory(self._database_url)
        import psycopg

        return psycopg.connect(self._database_url, connect_timeout=3)

    def load_traces(
        self,
        *,
        start_at: datetime | None = None,
        filters: Mapping[str, str] | None = None,
    ) -> list[TraceRecord]:
        clauses: list[str] = []
        parameters: list[object] = []
        if start_at is not None:
            clauses.append("t.created_at >= %s")
            parameters.append(start_at)
        for name, value in (filters or {}).items():
            if name not in FILTER_FIELDS:
                raise ValueError(f"Unsupported monitoring filter: {name}")
            if value:
                clauses.append(f"{FILTER_FIELDS[name]} = %s")
                parameters.append(value)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"{SELECT_TRACES_SQL}\n{where_sql}\nORDER BY t.created_at"
        try:
            with self._connect() as connection:
                cursor = connection.execute(sql, tuple(parameters))
                columns = [
                    item.name if hasattr(item, "name") else item[0]
                    for item in cursor.description
                ]
                rows = [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]
        except Exception as exc:
            raise MonitoringUnavailableError(
                "PostgreSQL monitoring data is unavailable. Check that the database is running, "
                "the schema is initialized, and monitoring configuration is valid."
            ) from exc
        return [trace_from_mapping(row) for row in rows]


def trace_from_mapping(row: Mapping[str, object]) -> TraceRecord:
    return TraceRecord(
        trace_id=str(row["trace_id"]),
        created_at=row["created_at"],  # type: ignore[arg-type]
        language=_optional_str(row.get("language")),
        route=_optional_str(row.get("route")),
        escalation_required=row.get("escalation_required"),  # type: ignore[arg-type]
        escalation_reason=_optional_str(row.get("escalation_reason")),
        retrieval_backend=_optional_str(row.get("retrieval_backend")),
        generation_mode=_optional_str(row.get("generation_mode")),
        total_latency_ms=float(row["total_latency_ms"]),
        retrieval_latency_ms=_optional_float(row.get("retrieval_latency_ms")),
        generation_latency_ms=_optional_float(row.get("generation_latency_ms")),
        input_tokens=_optional_int(row.get("input_tokens")),
        output_tokens=_optional_int(row.get("output_tokens")),
        total_tokens=_optional_int(row.get("total_tokens")),
        estimated_generation_cost_usd=_optional_float(
            row.get("estimated_generation_cost_usd")
        ),
        error_status=str(row["error_status"]),
        error_type=_optional_str(row.get("error_type")),
        feedback_rating=_optional_str(row.get("feedback_rating")),
    )


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)


def _optional_float(value: object) -> float | None:
    return None if value is None else float(value)


def _optional_int(value: object) -> int | None:
    return None if value is None else int(value)


def filter_records(
    records: Iterable[TraceRecord],
    *,
    start_at: datetime | None = None,
    language: str | None = None,
    route: str | None = None,
    generation_mode: str | None = None,
    retrieval_backend: str | None = None,
) -> list[TraceRecord]:
    """Apply the same semantics to demo data that PostgreSQL applies to real data."""
    return [
        record
        for record in records
        if (start_at is None or record.created_at >= start_at)
        and (language is None or record.language == language)
        and (route is None or record.route == route)
        and (generation_mode is None or record.generation_mode == generation_mode)
        and (retrieval_backend is None or record.retrieval_backend == retrieval_backend)
    ]


def percentile(values: Sequence[float], quantile: float) -> float | None:
    """Return a linearly interpolated percentile (inclusive endpoints)."""
    if not values:
        return None
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be between 0 and 1")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def summarize(records: Sequence[TraceRecord]) -> DashboardSummary:
    total = len(records)
    feedback = [item.feedback_rating for item in records if item.feedback_rating is not None]
    positive = sum(rating == "positive" for rating in feedback)
    tokens = [item.total_tokens for item in records if item.total_tokens is not None]
    costs = [
        item.estimated_generation_cost_usd
        for item in records
        if item.estimated_generation_cost_usd is not None
    ]
    return DashboardSummary(
        total_requests=total,
        escalation_rate=(
            sum(item.escalation_required is True for item in records) / total if total else None
        ),
        positive_feedback_rate=positive / len(feedback) if feedback else None,
        median_total_latency_ms=percentile(
            [item.total_latency_ms for item in records], 0.5
        ),
        feedback_count=len(feedback),
        feedback_coverage=len(feedback) / total if total else None,
        error_rate=(
            sum(item.error_status == "error" for item in records) / total
            if total
            else None
        ),
        total_tokens=sum(tokens) if tokens else None,
        estimated_cost_usd=sum(costs) if costs else None,
    )


def counts_by(records: Iterable[TraceRecord], field: str) -> list[dict[str, object]]:
    if field not in TraceRecord.__dataclass_fields__:
        raise ValueError(f"Unknown trace field: {field}")
    counts = Counter(getattr(record, field) or "unknown" for record in records)
    return [{"category": key, "requests": counts[key]} for key in sorted(counts)]


def _bucket_start(timestamp: datetime, grain: str) -> datetime:
    if grain == "hour":
        return timestamp.replace(minute=0, second=0, microsecond=0)
    return timestamp.replace(hour=0, minute=0, second=0, microsecond=0)


def time_grain(window_label: str) -> str:
    return "hour" if window_label == "Last 24 hours" else "day"


def volume_over_time(records: Iterable[TraceRecord], grain: str) -> list[dict[str, object]]:
    counts = Counter(_bucket_start(item.created_at, grain) for item in records)
    return [{"period": period, "requests": counts[period]} for period in sorted(counts)]


def escalation_over_time(records: Iterable[TraceRecord], grain: str) -> list[dict[str, object]]:
    grouped: dict[datetime, list[TraceRecord]] = defaultdict(list)
    for record in records:
        grouped[_bucket_start(record.created_at, grain)].append(record)
    return [
        {
            "period": period,
            "escalation_rate": sum(item.escalation_required is True for item in items)
            / len(items),
        }
        for period, items in sorted(grouped.items())
    ]


def latency_statistics(records: Sequence[TraceRecord]) -> list[dict[str, object]]:
    result = []
    for label, field in (
        ("Total", "total_latency_ms"),
        ("Retrieval", "retrieval_latency_ms"),
        ("Generation", "generation_latency_ms"),
    ):
        values = [float(value) for item in records if (value := getattr(item, field)) is not None]
        if values:
            result.append(
                {
                    "component": label,
                    "mean_ms": sum(values) / len(values),
                    "median_ms": percentile(values, 0.5),
                    "p95_ms": percentile(values, 0.95),
                }
            )
    return result


def feedback_distribution(records: Sequence[TraceRecord]) -> list[dict[str, object]]:
    counts = Counter(item.feedback_rating or "no feedback" for item in records)
    return [
        {"feedback": label, "requests": counts[label]}
        for label in ("positive", "negative", "no feedback")
        if counts[label]
    ]


def error_distribution(records: Sequence[TraceRecord]) -> list[dict[str, object]]:
    counts = Counter(
        "success" if item.error_status == "success" else item.error_type or "error"
        for item in records
    )
    return [{"status": label, "requests": counts[label]} for label in sorted(counts)]


def token_usage_over_time(records: Iterable[TraceRecord], grain: str) -> list[dict[str, object]]:
    totals: dict[datetime, dict[str, int]] = defaultdict(
        lambda: {"input": 0, "output": 0}
    )
    measured: set[datetime] = set()
    for item in records:
        period = _bucket_start(item.created_at, grain)
        if item.input_tokens is not None:
            totals[period]["input"] += item.input_tokens
            measured.add(period)
        if item.output_tokens is not None:
            totals[period]["output"] += item.output_tokens
            measured.add(period)
    return [
        {
            "period": period,
            "input_tokens": totals[period]["input"],
            "output_tokens": totals[period]["output"],
        }
        for period in sorted(measured)
    ]


def demo_records(now: datetime | None = None) -> list[TraceRecord]:
    """Create deterministic synthetic telemetry without touching PostgreSQL."""
    anchor = (now or datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0)
    routes = (
        "services_eligibility", "events_registration", "volunteering",
        "membership_donations", "human_review",
    )
    records = []
    for index in range(96):
        created_at = anchor - timedelta(hours=index * 10)
        route = routes[index % len(routes)]
        escalated = route == "human_review" or index % 17 == 0
        live = index % 9 == 0
        has_tokens = live and index % 18 == 0
        feedback = None if index % 3 else ("negative" if index % 12 == 0 else "positive")
        error = index % 23 == 0
        records.append(
            TraceRecord(
                trace_id=f"demo-{index:03d}", created_at=created_at,
                language="fr" if index % 3 == 0 else "en", route=route,
                escalation_required=escalated,
                escalation_reason="Sensitive or uncertain request" if escalated else None,
                retrieval_backend=("bm25" if index % 4 == 0 else "vector"),
                generation_mode="live" if live else "mock",
                total_latency_ms=95.0 + (index % 11) * 17.0 + (440 if live else 0),
                retrieval_latency_ms=32.0 + (index % 7) * 8.0,
                generation_latency_ms=55.0 + (index % 6) * 9.0 + (430 if live else 0),
                input_tokens=420 + index if has_tokens else None,
                output_tokens=90 + index % 30 if has_tokens else None,
                total_tokens=510 + index + index % 30 if has_tokens else None,
                estimated_generation_cost_usd=None,
                error_status="error" if error else "success",
                error_type="ValueError" if error else None,
                feedback_rating=feedback,
            )
        )
    return list(reversed(records))
