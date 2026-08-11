from __future__ import annotations

import unittest
from unittest.mock import patch
from pathlib import Path

from missiondesk.config import PROJECT_ROOT, Settings
from missiondesk.feedback import submit_feedback_once
from missiondesk.models import Intent, Language
from missiondesk.observability import (
    SCHEMA_SQL,
    InteractionTrace,
    PostgresObservabilityStore,
    UserFeedback,
)
from missiondesk.service import MissionDeskService


def monitoring_settings(enabled: bool = True) -> Settings:
    return Settings(
        openai_api_key="placeholder-only",
        openai_model="test-model",
        app_mode="mock",
        top_k=3,
        knowledge_base_path=Path(
            PROJECT_ROOT / "data" / "processed" / "knowledge_chunks.json"
        ),
        retrieval_backend="bm25",
        monitoring_enabled=enabled,
        database_url=(
            "postgresql://missiondesk:placeholder@localhost:5432/missiondesk"
            if enabled
            else None
        ),
    )


class MemoryStore:
    def __init__(self) -> None:
        self.traces: dict[str, InteractionTrace] = {}
        self.feedback: dict[str, UserFeedback] = {}

    def save_trace(self, trace: InteractionTrace) -> None:
        self.traces[trace.trace_id] = trace

    def save_feedback(self, feedback: UserFeedback) -> bool:
        if feedback.trace_id not in self.traces:
            raise ValueError("foreign key violation")
        if feedback.trace_id in self.feedback:
            return False
        self.feedback[feedback.trace_id] = feedback
        return True

    def close(self) -> None:
        return None


class FailingStore(MemoryStore):
    def save_trace(self, trace: InteractionTrace) -> None:
        raise ConnectionError("synthetic database outage")


class ObservabilityServiceTests(unittest.TestCase):
    def test_monitoring_disabled_does_not_write(self) -> None:
        store = MemoryStore()
        service = MissionDeskService(
            settings=monitoring_settings(enabled=False), observability_store=store
        )
        response = service.handle("I would like to volunteer. How do I apply?")
        self.assertIsNotNone(response.trace_id)
        self.assertEqual(store.traces, {})
        self.assertFalse(service.submit_feedback(response.trace_id, "positive"))

    def test_successful_trace_has_routing_retrieval_and_mock_metadata(self) -> None:
        store = MemoryStore()
        service = MissionDeskService(
            settings=monitoring_settings(), observability_store=store
        )
        response = service.handle("I would like to volunteer. How do I apply?")
        trace = store.traces[response.trace_id]

        self.assertEqual(trace.language, Language.ENGLISH.value)
        self.assertEqual(trace.intent, Intent.VOLUNTEERING.value)
        self.assertGreater(trace.routing_confidence, 0)
        self.assertFalse(trace.escalation_required)
        self.assertEqual(trace.retrieval_backend, "bm25")
        self.assertFalse(trace.query_rewriting_enabled)
        self.assertFalse(trace.reranking_enabled)
        self.assertEqual(trace.top_k, 3)
        self.assertEqual(trace.retrieved_documents[0]["document_id"], "vol-en-001")
        self.assertIsInstance(trace.retrieved_documents[0]["score"], float)
        self.assertEqual(trace.generation_mode, "mock")
        self.assertIsNone(trace.generation_model)
        self.assertEqual(trace.generation_prompt_version, "prompt_v1")
        self.assertIsNone(trace.input_tokens)
        self.assertIsNone(trace.output_tokens)
        self.assertIsNone(trace.total_tokens)
        self.assertIsNone(trace.estimated_generation_cost_usd)
        self.assertEqual(trace.response_citation_count, len(response.citations))
        self.assertGreaterEqual(trace.total_latency_ms, 0)
        self.assertGreaterEqual(trace.retrieval_latency_ms, 0)
        self.assertGreaterEqual(trace.generation_latency_ms, 0)
        self.assertEqual(trace.error_status, "success")

    def test_escalation_metadata_is_recorded(self) -> None:
        store = MemoryStore()
        service = MissionDeskService(
            settings=monitoring_settings(), observability_store=store
        )
        response = service.handle("Please diagnose my severe bleeding.")
        trace = store.traces[response.trace_id]
        self.assertEqual(trace.intent, Intent.HUMAN_REVIEW.value)
        self.assertTrue(trace.escalation_required)
        self.assertIsNotNone(trace.escalation_reason)

    def test_persistence_failure_does_not_change_answer(self) -> None:
        service = MissionDeskService(
            settings=monitoring_settings(), observability_store=FailingStore()
        )
        with self.assertLogs("missiondesk.service", level="WARNING"):
            response = service.handle("I would like to volunteer. How do I apply?")
        self.assertIn("[S1]", response.answer)
        self.assertEqual(response.intent, Intent.VOLUNTEERING)

    def test_request_failure_is_traced_without_error_message(self) -> None:
        store = MemoryStore()
        service = MissionDeskService(
            settings=monitoring_settings(), observability_store=store
        )
        with self.assertRaises(ValueError):
            service.handle(" ")
        trace = next(iter(store.traces.values()))
        self.assertEqual(trace.error_status, "error")
        self.assertEqual(trace.error_type, "ValueError")
        self.assertIsNone(trace.language)
        self.assertEqual(trace.inquiry_char_count, 0)

    def test_feedback_is_linked_rejects_invalid_and_deduplicates(self) -> None:
        store = MemoryStore()
        service = MissionDeskService(
            settings=monitoring_settings(), observability_store=store
        )
        response = service.handle("Comment puis-je m'inscrire au prochain atelier?")
        self.assertTrue(service.submit_feedback(response.trace_id, "positive"))
        saved = store.feedback[response.trace_id]
        self.assertEqual(saved.trace_id, response.trace_id)
        self.assertEqual(saved.rating, "positive")
        self.assertFalse(service.submit_feedback(response.trace_id, "negative"))
        with self.assertRaises(ValueError):
            service.submit_feedback(response.trace_id, "maybe")
        with self.assertRaises(ValueError):
            service.submit_feedback("not-a-uuid", "positive")

    def test_trace_serialization_excludes_inquiry_and_secrets(self) -> None:
        store = MemoryStore()
        service = MissionDeskService(
            settings=monitoring_settings(), observability_store=store
        )
        private_inquiry = "My private medical details include secret-marker-12345"
        response = service.handle(private_inquiry)
        payload = store.traces[response.trace_id].to_safe_dict()
        serialized = repr(payload)
        self.assertNotIn(private_inquiry, serialized)
        self.assertNotIn("secret-marker-12345", serialized)
        self.assertNotIn("placeholder@localhost", serialized)
        self.assertNotIn("api_key", serialized.lower())
        self.assertNotIn("prompt", payload)
        self.assertEqual(payload["inquiry_char_count"], len(private_inquiry))


class FeedbackIntegrationTests(unittest.TestCase):
    def test_ui_helper_marks_only_saved_trace_and_avoids_rerun_duplicate(self) -> None:
        class Service:
            def __init__(self) -> None:
                self.calls = 0

            def submit_feedback(self, trace_id: str, rating: str) -> bool:
                self.calls += 1
                return True

        service = Service()
        submitted: set[str] = set()
        trace_id = "a24e816f-4ad1-4bb5-a025-22f2f5881d76"
        self.assertTrue(submit_feedback_once(service, trace_id, "positive", submitted))
        self.assertFalse(submit_feedback_once(service, trace_id, "positive", submitted))
        self.assertEqual(service.calls, 1)

    def test_ui_helper_allows_retry_after_failed_save(self) -> None:
        class Service:
            def submit_feedback(self, trace_id: str, rating: str) -> bool:
                return False

        submitted: set[str] = set()
        self.assertFalse(
            submit_feedback_once(
                Service(),
                "a24e816f-4ad1-4bb5-a025-22f2f5881d76",
                "negative",
                submitted,
            )
        )
        self.assertEqual(submitted, set())


class SchemaTests(unittest.TestCase):
    def test_schema_is_idempotent_and_enforces_feedback_foreign_key(self) -> None:
        self.assertGreaterEqual(SCHEMA_SQL.count("CREATE TABLE IF NOT EXISTS"), 2)
        self.assertIn("JSONB", SCHEMA_SQL)
        self.assertIn("REFERENCES interaction_traces(trace_id)", SCHEMA_SQL)
        self.assertIn("UNIQUE (trace_id)", SCHEMA_SQL)
        self.assertIn("TIMESTAMPTZ", SCHEMA_SQL)

    def test_initialize_schema_can_be_called_repeatedly(self) -> None:
        executed: list[str] = []

        class Connection:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, sql, params=None):
                executed.append(sql)

        store = PostgresObservabilityStore(
            "postgresql://placeholder", connection_factory=lambda _: Connection()
        )
        store.initialize_schema()
        store.initialize_schema()
        self.assertEqual(executed, [SCHEMA_SQL, SCHEMA_SQL])

    def test_postgres_adapter_executes_parameterized_trace_and_feedback_inserts(self) -> None:
        memory = MemoryStore()
        service = MissionDeskService(
            settings=monitoring_settings(), observability_store=memory
        )
        response = service.handle("I would like to volunteer. How do I apply?")
        trace = memory.traces[response.trace_id]
        executed: list[tuple[str, dict | None]] = []

        class Cursor:
            def fetchone(self):
                return ("saved",)

        class Connection:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, sql, params=None):
                executed.append((sql, params))
                return Cursor()

        postgres = PostgresObservabilityStore(
            "postgresql://placeholder", connection_factory=lambda _: Connection()
        )
        postgres.save_trace(trace)
        feedback = UserFeedback(
            feedback_id="4fa9719f-25ad-453b-a368-34e72c8d69a2",
            trace_id=trace.trace_id,
            created_at=trace.created_at,
            rating="positive",
        )
        self.assertTrue(postgres.save_feedback(feedback))
        self.assertIn("INSERT INTO interaction_traces", executed[0][0])
        self.assertEqual(executed[0][1]["trace_id"], trace.trace_id)
        self.assertNotIn("database_url", executed[0][1])
        self.assertIn("ON CONFLICT (trace_id) DO NOTHING", executed[1][0])
        self.assertEqual(executed[1][1]["rating"], "positive")


class MonitoringConfigurationTests(unittest.TestCase):
    def test_monitoring_environment_configuration_is_explicit(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "MONITORING_ENABLED": "true",
                "DATABASE_URL": "postgresql://missiondesk:local@localhost/missiondesk",
                "MISSIONDESK_MODE": "mock",
                "RETRIEVAL_BACKEND": "bm25",
            },
            clear=False,
        ):
            settings = Settings.from_env()
        self.assertTrue(settings.monitoring_enabled)
        self.assertEqual(
            settings.database_url,
            "postgresql://missiondesk:local@localhost/missiondesk",
        )


if __name__ == "__main__":
    unittest.main()
