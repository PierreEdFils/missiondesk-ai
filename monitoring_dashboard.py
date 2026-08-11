"""Standalone operator dashboard for MissionDesk PostgreSQL telemetry."""

from __future__ import annotations

from typing import Sequence

import streamlit as st

from missiondesk.config import Settings
from missiondesk.monitoring import (
    TIME_WINDOWS,
    MonitoringUnavailableError,
    PostgresMonitoringRepository,
    TraceRecord,
    counts_by,
    demo_records,
    error_distribution,
    escalation_over_time,
    feedback_distribution,
    filter_records,
    latency_statistics,
    summarize,
    time_grain,
    token_usage_over_time,
    volume_over_time,
    window_start,
)


st.set_page_config(
    page_title="MissionDesk Monitoring",
    page_icon="📊",
    layout="wide",
)


@st.cache_data(ttl=30, show_spinner=False)
def load_postgres_records(database_url: str, start_at) -> list[TraceRecord]:
    return PostgresMonitoringRepository(database_url).load_traces(start_at=start_at)


def metric_value(value: float | None, *, kind: str) -> str:
    if value is None:
        return "N/A"
    if kind == "percent":
        return f"{value:.1%}"
    if kind == "latency":
        return f"{value:,.0f} ms"
    if kind == "cost":
        return f"${value:,.4f}"
    return f"{value:,.0f}"


def friendly_category(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        {**row, "category": str(row["category"]).replace("_", " ").title()}
        for row in rows
    ]


def distinct(records: Sequence[TraceRecord], field: str) -> list[str]:
    return sorted(
        {str(value) for item in records if (value := getattr(item, field)) is not None}
    )


settings = Settings.from_env()

st.title("MissionDesk Monitoring")
st.caption(
    "Operational view of privacy-safe interaction traces and explicit user feedback. "
    "No raw inquiries or rendered prompts are collected or displayed."
)

with st.sidebar:
    st.header("Filters")
    window_label = st.selectbox("Time window", list(TIME_WINDOWS), index=1)
    st.caption("Dashboard data refreshes at most every 30 seconds.")

start_at = window_start(window_label)
if settings.monitoring_dashboard_demo:
    st.warning(
        "DEMO / SYNTHETIC MONITORING DATA — these records are deterministic examples, "
        "not real users, traffic, performance, cost, or satisfaction."
    )
    period_records = filter_records(demo_records(), start_at=start_at)
else:
    if not settings.monitoring_enabled:
        st.info(
            "Monitoring is disabled. Set MONITORING_ENABLED=true and configure DATABASE_URL, "
            "or explicitly opt into synthetic UI data with MONITORING_DASHBOARD_DEMO=true."
        )
        st.stop()
    if not settings.database_url:
        st.info(
            "Monitoring is enabled but DATABASE_URL is not configured. Add the PostgreSQL "
            "connection setting and initialize the Prompt 7 monitoring schema."
        )
        st.stop()
    try:
        period_records = load_postgres_records(settings.database_url, start_at)
    except MonitoringUnavailableError as exc:
        st.error(str(exc))
        st.caption("The community-member intake application remains available independently.")
        st.stop()

with st.sidebar:
    all_label = "All"
    language = st.selectbox("Language", [all_label, *distinct(period_records, "language")])
    route = st.selectbox("Route", [all_label, *distinct(period_records, "route")])
    generation_mode = st.selectbox(
        "Generation mode", [all_label, *distinct(period_records, "generation_mode")]
    )
    retrieval_backend = st.selectbox(
        "Retrieval backend", [all_label, *distinct(period_records, "retrieval_backend")]
    )

records = filter_records(
    period_records,
    language=None if language == all_label else language,
    route=None if route == all_label else route,
    generation_mode=None if generation_mode == all_label else generation_mode,
    retrieval_backend=None if retrieval_backend == all_label else retrieval_backend,
)

if not records:
    st.info("No interaction traces match this time window and filter combination.")
    st.stop()

summary = summarize(records)
first_row = st.columns(4)
first_row[0].metric("Total requests", f"{summary.total_requests:,}")
first_row[1].metric(
    "Escalation rate", metric_value(summary.escalation_rate, kind="percent")
)
first_row[2].metric(
    "Positive feedback rate", metric_value(summary.positive_feedback_rate, kind="percent")
)
first_row[3].metric(
    "Median total latency", metric_value(summary.median_total_latency_ms, kind="latency")
)
second_row = st.columns(4)
second_row[0].metric(
    "Feedback coverage", metric_value(summary.feedback_coverage, kind="percent"),
    help="Traces with submitted feedback divided by all traces.",
)
second_row[1].metric("Error rate", metric_value(summary.error_rate, kind="percent"))
second_row[2].metric(
    "Measured tokens", metric_value(summary.total_tokens, kind="number"),
    help="Sum of non-null total-token telemetry; rows without usage are excluded.",
)
second_row[3].metric(
    "Estimated generation cost", metric_value(summary.estimated_cost_usd, kind="cost"),
    help="Sum of non-null application estimates; rows without cost telemetry are excluded.",
)
st.caption(
    f"Positive feedback rate uses submitted feedback only ({summary.feedback_count:,} response(s)); "
    "unrated requests are not treated as positive. N/A means telemetry was not measured."
)

grain = time_grain(window_label)

st.subheader("Traffic and routing")
traffic_left, traffic_right = st.columns(2)
with traffic_left:
    st.markdown("#### Request volume over time")
    st.line_chart(volume_over_time(records, grain), x="period", y="requests")
with traffic_right:
    st.markdown("#### Route distribution")
    st.bar_chart(friendly_category(counts_by(records, "route")), x="category", y="requests")

language_col, backend_col = st.columns(2)
with language_col:
    st.markdown("#### Language distribution")
    st.bar_chart(counts_by(records, "language"), x="category", y="requests")
with backend_col:
    st.markdown("#### Retrieval backend distribution")
    st.bar_chart(
        friendly_category(counts_by(records, "retrieval_backend")),
        x="category", y="requests",
    )

st.subheader("Safety and quality")
safety_left, safety_right = st.columns(2)
with safety_left:
    st.markdown("#### Escalation rate over time")
    st.line_chart(escalation_over_time(records, grain), x="period", y="escalation_rate")
    st.caption("Escalated traces divided by all traces in each period.")
with safety_right:
    st.markdown("#### Explicit feedback and coverage")
    st.bar_chart(feedback_distribution(records), x="feedback", y="requests")
    st.caption("No-feedback traces remain a separate category.")

st.subheader("Performance and reliability")
performance_left, performance_right = st.columns(2)
with performance_left:
    st.markdown("#### Latency by component")
    st.bar_chart(
        latency_statistics(records),
        x="component", y=["mean_ms", "median_ms", "p95_ms"],
    )
    st.caption(
        "p95 uses linearly interpolated measured milliseconds; missing components are omitted."
    )
with performance_right:
    st.markdown("#### Request outcomes and errors")
    st.bar_chart(error_distribution(records), x="status", y="requests")
    st.caption("Errors are grouped by stored exception class; no error messages are persisted.")

generation_left, generation_right = st.columns(2)
with generation_left:
    st.markdown("#### Generation mode usage")
    st.bar_chart(
        friendly_category(counts_by(records, "generation_mode")),
        x="category", y="requests",
    )
with generation_right:
    st.markdown("#### Measured token usage over time")
    token_rows = token_usage_over_time(records, grain)
    if token_rows:
        st.bar_chart(token_rows, x="period", y=["input_tokens", "output_tokens"])
    else:
        st.info(
            "Token telemetry is unavailable for the selected traces (for example, mock mode)."
        )

st.caption(
    "Source: PostgreSQL interaction_traces joined to user_feedback. Approved document identifiers "
    "may be stored for tracing, but raw inquiries, prompts, credentials, and raw model objects are not."
)
