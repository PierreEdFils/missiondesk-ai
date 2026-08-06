from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import duckdb
from fastembed import TextEmbedding

from missiondesk.config import (
    DEFAULT_EMBEDDING_CACHE_PATH,
    DEFAULT_EMBEDDING_MODEL,
    PROJECT_ROOT,
)
from missiondesk.models import Intent, Language
from missiondesk.vector_index import FastEmbedEmbedder, build_vector_index
from missiondesk.vector_retrieval import VectorKnowledgeRepository


PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "knowledge_chunks.json"


class RealVectorIntegrationTests(unittest.TestCase):
    def test_real_fastembed_qdrant_english_and_french_retrieval(self) -> None:
        supported = {
            item["model"]: item for item in TextEmbedding.list_supported_models()
        }
        model = supported[DEFAULT_EMBEDDING_MODEL]
        self.assertEqual(model["dim"], 384)
        self.assertEqual(model["license"], "apache-2.0")

        with tempfile.TemporaryDirectory(prefix="missiondesk real vectors ") as directory:
            root = Path(directory)
            database = root / "source with spaces" / "missiondesk.duckdb"
            database.parent.mkdir(parents=True)
            with duckdb.connect(str(database)) as connection:
                connection.execute("CREATE SCHEMA missiondesk_data")
                connection.execute(
                    "CREATE TABLE missiondesk_data.knowledge_chunks AS "
                    "SELECT * FROM read_json_auto(?)",
                    [str(PROCESSED_PATH)],
                )

            qdrant_path = root / "qdrant with spaces"
            embedder = FastEmbedEmbedder(
                DEFAULT_EMBEDDING_MODEL, DEFAULT_EMBEDDING_CACHE_PATH
            )
            report = build_vector_index(
                database,
                qdrant_path=qdrant_path,
                cache_dir=DEFAULT_EMBEDDING_CACHE_PATH,
                rebuild=True,
                embedder=embedder,
            )
            self.assertEqual(report.qdrant_point_count, 38)

            repository = VectorKnowledgeRepository(
                qdrant_path,
                "missiondesk_chunks",
                DEFAULT_EMBEDDING_MODEL,
                DEFAULT_EMBEDDING_CACHE_PATH,
                embedder=embedder,
            )
            try:
                english = repository.search(
                    "I want to contribute my time to the community. Where do I begin?",
                    Language.ENGLISH,
                    Intent.VOLUNTEERING,
                    top_k=3,
                )
                french = repository.search(
                    "Je cherche une activité communautaire; comment réserver ma place?",
                    Language.FRENCH,
                    Intent.EVENTS_REGISTRATION,
                    top_k=3,
                )
            finally:
                repository.close()

            self.assertTrue(english)
            self.assertTrue(french)
            self.assertEqual(english[0].document.document_id, "vol-en-001")
            self.assertEqual(french[0].document.document_id, "evt-fr-001")
            self.assertTrue(
                all(item.document.language == Language.ENGLISH for item in english)
            )
            self.assertTrue(
                all(item.document.language == Language.FRENCH for item in french)
            )
            self.assertTrue(
                all(item.document.intent == Intent.VOLUNTEERING for item in english)
            )
            self.assertTrue(
                all(item.document.intent == Intent.EVENTS_REGISTRATION for item in french)
            )


if __name__ == "__main__":
    unittest.main()
