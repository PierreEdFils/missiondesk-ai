"""Docker-stack configuration tests that do not require a Docker daemon."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from missiondesk.bootstrap import bootstrap


ROOT = Path(__file__).resolve().parents[1]


class DockerComposeConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        cls.dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    def test_safe_measured_defaults_are_explicit(self) -> None:
        self.assertIn("MISSIONDESK_MODE: mock", self.compose)
        self.assertIn('MONITORING_ENABLED: "true"', self.compose)
        self.assertIn("RETRIEVAL_BACKEND: vector", self.compose)
        self.assertIn('QUERY_REWRITING_ENABLED: "false"', self.compose)
        self.assertIn('RERANKING_ENABLED: "false"', self.compose)
        self.assertNotIn("OPENAI_API_KEY:", self.compose)

    def test_completion_and_health_dependencies_are_declared(self) -> None:
        self.assertGreaterEqual(self.compose.count("condition: service_healthy"), 3)
        self.assertEqual(self.compose.count("condition: service_completed_successfully"), 2)
        self.assertIn("pg_isready", self.compose)
        self.assertEqual(self.compose.count("/_stcore/health"), 2)

    def test_postgres_is_internal_and_runtime_is_shared_only_where_needed(self) -> None:
        postgres_section = self.compose.split("  postgres:", 1)[1].split(
            "  bootstrap:", 1
        )[0]
        dashboard_section = self.compose.split("  dashboard:", 1)[1].split(
            "\nvolumes:", 1
        )[0]
        self.assertNotIn("ports:", postgres_section)
        self.assertNotIn("missiondesk-runtime", dashboard_section)
        self.assertEqual(self.compose.count("missiondesk-runtime:/app/data/runtime"), 2)

    def test_one_image_supports_both_streamlit_entrypoints(self) -> None:
        self.assertIn("python:3.12.11-slim-bookworm", self.dockerfile)
        self.assertIn("streamlit_app.py monitoring_dashboard.py", self.dockerfile)
        self.assertEqual(self.compose.count("image: missiondesk-ai:prompt9"), 3)


class BootstrapTests(unittest.TestCase):
    @patch("missiondesk.bootstrap.PostgresObservabilityStore")
    @patch("missiondesk.bootstrap.build_vector_index")
    @patch("missiondesk.bootstrap.ingest")
    @patch("missiondesk.bootstrap.Settings.from_env")
    def test_bootstrap_runs_existing_initializers_in_order(
        self, settings_from_env: Mock, ingest: Mock, vector: Mock, postgres: Mock
    ) -> None:
        settings = Mock(
            database_url="postgresql://configured",
            knowledge_base_path=Path("runtime.duckdb"),
            qdrant_path=Path("qdrant"),
            vector_collection="chunks",
            embedding_model="model",
            embedding_cache_dir=Path("cache"),
        )
        settings_from_env.return_value = settings
        ingest.return_value = Mock(raw_document_count=30, processed_chunk_count=38)
        vector.return_value = Mock(qdrant_point_count=38)
        postgres.return_value.initialize_schema = Mock()

        with patch("missiondesk.bootstrap.asdict", side_effect=[{"docs": 30}, {"points": 38}]):
            report = bootstrap()

        ingest.assert_called_once_with(database_path=settings.knowledge_base_path)
        vector.assert_called_once_with(
            database_path=settings.knowledge_base_path,
            qdrant_path=settings.qdrant_path,
            collection=settings.vector_collection,
            model_name=settings.embedding_model,
            cache_dir=settings.embedding_cache_dir,
        )
        postgres.assert_called_once_with(settings.database_url)
        postgres.return_value.initialize_schema.assert_called_once_with()
        self.assertEqual(report["postgres_schema"], "ready")

    @patch.dict(os.environ, {}, clear=False)
    @patch("missiondesk.bootstrap.Settings.from_env")
    def test_bootstrap_requires_postgres_url(self, settings_from_env: Mock) -> None:
        settings_from_env.return_value = Mock(database_url=None)
        with self.assertRaisesRegex(RuntimeError, "DATABASE_URL"):
            bootstrap()


if __name__ == "__main__":
    unittest.main()
