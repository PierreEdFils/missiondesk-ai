from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from missiondesk.config import PROJECT_ROOT, Settings
from missiondesk.monitoring import (
    MonitoringUnavailableError,
    PostgresMonitoringRepository,
    TraceRecord,
    counts_by,
    demo_records,
    feedback_distribution,
    filter_records,
    latency_statistics,
    percentile,
    summarize,
    token_usage_over_time,
    window_start,
)


NOW = datetime(2026, 8, 11, 12, tzinfo=timezone.utc)


def record(
    index: int,
    *,
    created_at: datetime | None = None,
    language: str = "en",
    route: str = "volunteering",
    escalated: bool = False,
    feedback: str | None = None,
    total_latency_ms: float = 100.0,
    retrieval_latency_ms: float | None = 20.0,
    generation_latency_ms: float | None = 70.0,
    total_tokens: int | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cost: float | None = None,
    error_status: str = "success",
) -> TraceRecord:
    return TraceRecord(
        trace_id=f"trace-{index}",
        created_at=created_at or NOW,
        language=language,
        route=route,
        escalation_required=escalated,
        escalation_reason="review" if escalated else None,
        retrieval_backend="bm25",
        generation_mode="mock",
        total_latency_ms=total_latency_ms,
        retrieval_latency_ms=retrieval_latency_ms,
        generation_latency_ms=generation_latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        estimated_generation_cost_usd=cost,
        error_status=error_status,
        error_type="ValueError" if error_status == "error" else None,
        feedback_rating=feedback,
    )


class DashboardCalculationTests(unittest.TestCase):
    def test_no_rows_use_na_semantics(self) -> None:
        summary = summarize([])
        self.assertEqual(summary.total_requests, 0)
        self.assertIsNone(summary.escalation_rate)
        self.assertIsNone(summary.positive_feedback_rate)
        self.assertIsNone(summary.feedback_coverage)
        self.assertIsNone(summary.median_total_latency_ms)
        self.assertIsNone(summary.total_tokens)
        self.assertIsNone(summary.estimated_cost_usd)
        self.assertEqual(latency_statistics([]), [])

    def test_counts_rates_latency_and_feedback_denominators(self) -> None:
        rows = [
            record(1, feedback="positive", total_latency_ms=100),
            record(2, language="fr", route="human_review", escalated=True,
                   feedback="negative", total_latency_ms=200),
            record(3, language="fr", route="human_review", escalated=True,
                   total_latency_ms=300),
            record(4, total_latency_ms=400, error_status="error"),
        ]
        summary = summarize(rows)
        self.assertEqual(summary.total_requests, 4)
        self.assertEqual(summary.escalation_rate, 0.5)
        self.assertEqual(summary.positive_feedback_rate, 0.5)
        self.assertEqual(summary.feedback_count, 2)
        self.assertEqual(summary.feedback_coverage, 0.5)
        self.assertEqual(summary.median_total_latency_ms, 250)
        self.assertEqual(summary.error_rate, 0.25)
        self.assertEqual(
            counts_by(rows, "route"),
            [
                {"category": "human_review", "requests": 2},
                {"category": "volunteering", "requests": 2},
            ],
        )
        self.assertEqual(
            counts_by(rows, "language"),
            [{"category": "en", "requests": 2}, {"category": "fr", "requests": 2}],
        )
        self.assertEqual(
            feedback_distribution(rows),
            [
                {"feedback": "positive", "requests": 1},
                {"feedback": "negative", "requests": 1},
                {"feedback": "no feedback", "requests": 2},
            ],
        )

    def test_percentile_and_latency_component_nulls(self) -> None:
        rows = [
            record(1, total_latency_ms=100, retrieval_latency_ms=None,
                   generation_latency_ms=50),
            record(2, total_latency_ms=200, retrieval_latency_ms=None,
                   generation_latency_ms=150),
        ]
        self.assertEqual(percentile([100, 200], 0.95), 195)
        stats = latency_statistics(rows)
        self.assertEqual([item["component"] for item in stats], ["Total", "Generation"])
        self.assertEqual(stats[0]["mean_ms"], 150)
        self.assertEqual(stats[0]["median_ms"], 150)
        self.assertEqual(stats[0]["p95_ms"], 195)

    def test_null_token_and_cost_are_not_fabricated(self) -> None:
        missing = summarize([record(1), record(2)])
        self.assertIsNone(missing.total_tokens)
        self.assertIsNone(missing.estimated_cost_usd)
        self.assertEqual(token_usage_over_time([record(1)], "day"), [])

        measured = summarize(
            [record(1, total_tokens=0, input_tokens=0, output_tokens=0, cost=0.0)]
        )
        self.assertEqual(measured.total_tokens, 0)
        self.assertEqual(measured.estimated_cost_usd, 0.0)
        self.assertEqual(len(token_usage_over_time(
            [record(1, input_tokens=0, output_tokens=0)], "day"
        )), 1)

    def test_time_window_and_segmentation_filters(self) -> None:
        rows = [
            record(1, created_at=NOW - timedelta(hours=2), language="en"),
            record(2, created_at=NOW - timedelta(days=2), language="fr",
                   route="events_registration"),
            record(3, created_at=NOW - timedelta(days=40), language="fr"),
        ]
        start = window_start("Last 7 days", NOW)
        self.assertEqual(filter_records(rows, start_at=start), rows[:2])
        self.assertEqual(filter_records(rows, language="fr"), rows[1:])
        self.assertEqual(filter_records(rows, route="events_registration"), [rows[1]])
        self.assertIsNone(window_start("All available data", NOW))


class MonitoringRepositoryTests(unittest.TestCase):
    def test_query_uses_bound_parameters_for_window_and_filters(self) -> None:
        executed = []
        row = record(1)
        values = [
            row.trace_id, row.created_at, row.language, row.route,
            row.escalation_required, row.escalation_reason, row.retrieval_backend,
            row.generation_mode, row.total_latency_ms, row.retrieval_latency_ms,
            row.generation_latency_ms, row.input_tokens, row.output_tokens,
            row.total_tokens, row.estimated_generation_cost_usd, row.error_status,
            row.error_type, row.feedback_rating,
        ]
        names = [
            "trace_id", "created_at", "language", "route", "escalation_required",
            "escalation_reason", "retrieval_backend", "generation_mode",
            "total_latency_ms", "retrieval_latency_ms", "generation_latency_ms",
            "input_tokens", "output_tokens", "total_tokens",
            "estimated_generation_cost_usd", "error_status", "error_type",
            "feedback_rating",
        ]

        class Description:
            def __init__(self, name):
                self.name = name

        class Cursor:
            description = [Description(name) for name in names]

            def fetchall(self):
                return [tuple(values)]

        class Connection:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, sql, params):
                executed.append((sql, params))
                return Cursor()

        repository = PostgresMonitoringRepository(
            "postgresql://user:secret@host/db", connection_factory=lambda _: Connection()
        )
        loaded = repository.load_traces(
            start_at=NOW - timedelta(days=7),
            filters={"language": "en", "route": "volunteering"},
        )
        sql, params = executed[0]
        self.assertEqual(len(loaded), 1)
        self.assertIn("t.created_at >= %s", sql)
        self.assertIn("t.language = %s", sql)
        self.assertIn("t.intent = %s", sql)
        self.assertNotIn("volunteering", sql)
        self.assertEqual(params[1:], ("en", "volunteering"))

    def test_database_failure_returns_secret_safe_error(self) -> None:
        secret = "do-not-leak-password"

        def fail(_):
            raise ConnectionError(f"could not connect with {secret}")

        repository = PostgresMonitoringRepository(
            f"postgresql://user:{secret}@host/db", connection_factory=fail
        )
        with self.assertRaises(MonitoringUnavailableError) as raised:
            repository.load_traces()
        message = str(raised.exception)
        self.assertNotIn(secret, message)
        self.assertNotIn("postgresql://", message)
        self.assertIn("PostgreSQL monitoring data is unavailable", message)


class DemoDataTests(unittest.TestCase):
    def test_demo_data_is_deterministic_and_contains_missing_usage(self) -> None:
        first = demo_records(NOW)
        second = demo_records(NOW)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 96)
        self.assertTrue(any(item.language == "fr" for item in first))
        self.assertTrue(any(item.route == "human_review" for item in first))
        self.assertTrue(any(item.feedback_rating == "positive" for item in first))
        self.assertTrue(any(item.feedback_rating == "negative" for item in first))
        self.assertTrue(any(item.total_tokens is None for item in first))

    def test_demo_mode_is_explicit_environment_configuration(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "MONITORING_DASHBOARD_DEMO": "true",
                "MISSIONDESK_MODE": "mock",
                "RETRIEVAL_BACKEND": "bm25",
            },
            clear=False,
        ):
            settings = Settings.from_env()
        self.assertTrue(settings.monitoring_dashboard_demo)

    def test_dashboard_demo_renders_kpis_and_sections_without_exception(self) -> None:
        from streamlit.testing.v1 import AppTest

        with patch.dict(
            "os.environ",
            {
                "MONITORING_DASHBOARD_DEMO": "true",
                "MONITORING_ENABLED": "false",
                "MISSIONDESK_MODE": "mock",
                "RETRIEVAL_BACKEND": "bm25",
            },
            clear=False,
        ):
            app = AppTest.from_file(
                str(PROJECT_ROOT / "monitoring_dashboard.py"), default_timeout=20
            ).run()
        self.assertEqual(list(app.exception), [])
        self.assertEqual(len(app.metric), 8)
        self.assertEqual(
            [item.value for item in app.subheader],
            ["Traffic and routing", "Safety and quality", "Performance and reliability"],
        )
        self.assertTrue(
            any("DEMO / SYNTHETIC" in item.value for item in app.warning)
        )


if __name__ == "__main__":
    unittest.main()
