from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import duckdb

from missiondesk.config import DEFAULT_EMBEDDING_MODEL, PROJECT_ROOT, Settings
from missiondesk.models import Intent, KnowledgeDocument, Language
from missiondesk.service import MissionDeskService
from missiondesk.vector_index import VECTOR_DIMENSION, build_vector_index
from missiondesk.vector_retrieval import VectorKnowledgeRepository


PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "knowledge_chunks.json"


class DeterministicEmbedder:
    model_name = DEFAULT_EMBEDDING_MODEL
    dimension = VECTOR_DIMENSION
    cache_was_present = None

    @staticmethod
    def _vector(text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [((digest[index % len(digest)] / 255.0) + 0.01) for index in range(384)]

    def embed_documents(self, texts: list[str], batch_size: int) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class VectorRetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary_directory = tempfile.TemporaryDirectory(prefix="missiondesk retrieval ")
        cls.root = Path(cls.temporary_directory.name)
        cls.database = cls.root / "database with spaces" / "missiondesk.duckdb"
        cls.database.parent.mkdir(parents=True)
        with duckdb.connect(str(cls.database)) as connection:
            connection.execute("CREATE SCHEMA missiondesk_data")
            connection.execute(
                "CREATE TABLE missiondesk_data.knowledge_chunks AS "
                "SELECT * FROM read_json_auto(?)",
                [str(PROCESSED_PATH)],
            )
        cls.qdrant_path = cls.root / "qdrant path with spaces"
        cls.cache = cls.root / "cache path with spaces"
        build_vector_index(
            cls.database,
            qdrant_path=cls.qdrant_path,
            cache_dir=cls.cache,
            embedder=DeterministicEmbedder(),
        )
        cls.repository = VectorKnowledgeRepository(
            cls.qdrant_path,
            "missiondesk_chunks",
            DEFAULT_EMBEDDING_MODEL,
            cls.cache,
            embedder=DeterministicEmbedder(),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.repository.close()
        cls.temporary_directory.cleanup()

    def test_english_language_route_current_filters_and_payload_conversion(self) -> None:
        results = self.repository.search(
            "contribute time in my neighbourhood",
            Language.ENGLISH,
            Intent.VOLUNTEERING,
            top_k=10,
        )
        self.assertTrue(results)
        self.assertTrue(
            all(item.document.language == Language.ENGLISH for item in results)
        )
        self.assertTrue(
            all(item.document.intent == Intent.VOLUNTEERING for item in results)
        )
        self.assertTrue(
            all(item.document.publication_status == "current" for item in results)
        )
        self.assertTrue(
            all(isinstance(item.document, KnowledgeDocument) for item in results)
        )
        self.assertTrue(all(item.document.source_url for item in results))

    def test_french_language_filter(self) -> None:
        results = self.repository.search(
            "offrir du temps pour aider mon quartier",
            Language.FRENCH,
            Intent.VOLUNTEERING,
            top_k=10,
        )
        self.assertTrue(results)
        self.assertTrue(
            all(item.document.language == Language.FRENCH for item in results)
        )
        self.assertTrue(
            all(item.document.intent == Intent.VOLUNTEERING for item in results)
        )

    def test_top_k_document_deduplication_and_deterministic_order(self) -> None:
        first = self.repository.search(
            "volunteer application orientation",
            Language.ENGLISH,
            Intent.VOLUNTEERING,
            top_k=2,
        )
        second = self.repository.search(
            "volunteer application orientation",
            Language.ENGLISH,
            Intent.VOLUNTEERING,
            top_k=2,
        )
        self.assertLessEqual(len(first), 2)
        self.assertEqual(
            len({item.document.document_id for item in first}), len(first)
        )
        self.assertEqual(
            [(item.document.chunk_id, item.score) for item in first],
            [(item.document.chunk_id, item.score) for item in second],
        )

    def test_service_operates_with_vector_repository_and_mock_generation(self) -> None:
        settings = Settings(
            openai_api_key=None,
            openai_model="unused",
            app_mode="mock",
            top_k=3,
            knowledge_base_path=PROCESSED_PATH,
            retrieval_backend="vector",
            qdrant_path=self.qdrant_path,
            vector_collection="missiondesk_chunks",
            embedding_model=DEFAULT_EMBEDDING_MODEL,
            embedding_cache_dir=self.cache,
        )
        service = MissionDeskService(settings=settings, repository=self.repository)
        response = service.handle("I would like to volunteer in my community.")
        self.assertEqual(response.retrieval_backend, "vector")
        self.assertEqual(response.mode, "mock")
        self.assertFalse(response.escalation_required)
        self.assertTrue(response.citations)

    def test_human_review_remains_authoritative_in_vector_mode(self) -> None:
        settings = Settings(
            openai_api_key=None,
            openai_model="unused",
            app_mode="mock",
            top_k=3,
            knowledge_base_path=PROCESSED_PATH,
            retrieval_backend="vector",
        )
        service = MissionDeskService(settings=settings, repository=self.repository)
        response = service.handle("Please diagnose my severe bleeding.")
        self.assertEqual(response.intent, Intent.HUMAN_REVIEW)
        self.assertTrue(response.escalation_required)

    def test_missing_vector_index_fails_without_fallback(self) -> None:
        settings = Settings(
            openai_api_key=None,
            openai_model="unused",
            app_mode="mock",
            top_k=3,
            knowledge_base_path=PROCESSED_PATH,
            retrieval_backend="vector",
            qdrant_path=self.root / "missing vector index",
        )
        with self.assertRaisesRegex(RuntimeError, "vector_index"):
            MissionDeskService(settings=settings)


if __name__ == "__main__":
    unittest.main()
