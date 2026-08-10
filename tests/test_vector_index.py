from __future__ import annotations

import hashlib
import gc
import tempfile
import unittest
from pathlib import Path

import duckdb
from qdrant_client import QdrantClient, models

from missiondesk.config import DEFAULT_EMBEDDING_MODEL, PROJECT_ROOT
from missiondesk.vector_index import (
    VECTOR_DIMENSION,
    build_vector_index,
    stable_point_id,
)


PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "knowledge_chunks.json"
EXPECTED_CHECKSUM = "cd16fd09913c304bd5dc7ecc893d238e28cf6e30699e455c4e1e2bde6d9b1e9f"
EXPECTED_ROUTES = {
    "events_registration": 8,
    "human_review": 8,
    "membership_donations": 6,
    "services_eligibility": 8,
    "volunteering": 8,
}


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


def create_test_database(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(path)) as connection:
        connection.execute("CREATE SCHEMA missiondesk_data")
        connection.execute(
            "CREATE TABLE missiondesk_data.knowledge_chunks AS "
            "SELECT * FROM read_json_auto(?)",
            [str(PROCESSED_PATH)],
        )


class VectorIndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary_directory = tempfile.TemporaryDirectory(prefix="missiondesk vector ")
        cls.root = Path(cls.temporary_directory.name)
        cls.database = cls.root / "path with spaces" / "missiondesk.duckdb"
        cls.qdrant_path = cls.root / "path with spaces" / "qdrant storage"
        cls.cache = cls.root / "model cache"
        create_test_database(cls.database)
        cls.first = build_vector_index(
            cls.database,
            qdrant_path=cls.qdrant_path,
            cache_dir=cls.cache,
            embedder=DeterministicEmbedder(),
        )
        cls.second = build_vector_index(
            cls.database,
            qdrant_path=cls.qdrant_path,
            cache_dir=cls.cache,
            embedder=DeterministicEmbedder(),
        )
        client = QdrantClient(path=str(cls.qdrant_path))
        try:
            client.create_collection(
                "unrelated_collection",
                vectors_config=models.VectorParams(
                    size=2, distance=models.Distance.DOT
                ),
            )
        finally:
            client.close()
        cls.rebuild = build_vector_index(
            cls.database,
            qdrant_path=cls.qdrant_path,
            cache_dir=cls.cache,
            rebuild=True,
            embedder=DeterministicEmbedder(),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        # Qdrant's local SQLite objects can participate in cycles. On Windows an
        # uncollected closed client may retain the file handle until the next GC.
        gc.collect()
        cls.temporary_directory.cleanup()

    def test_exact_model_configuration_and_stable_uuid(self) -> None:
        self.assertEqual(
            DEFAULT_EMBEDDING_MODEL,
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        self.assertEqual(VECTOR_DIMENSION, 384)
        self.assertEqual(
            stable_point_id("vol-en-001::chunk-001"),
            stable_point_id("vol-en-001::chunk-001"),
        )
        self.assertNotEqual(
            stable_point_id("vol-en-001::chunk-001"),
            stable_point_id("vol-en-001::chunk-002"),
        )

    def test_first_second_and_rebuild_are_logically_identical(self) -> None:
        for report in (self.first, self.second, self.rebuild):
            self.assertEqual(report.qdrant_point_count, 38)
            self.assertEqual(report.distinct_chunk_id_count, 38)
            self.assertEqual(report.distinct_document_count, 30)
            self.assertEqual(report.language_counts, {"en": 19, "fr": 19})
            self.assertEqual(report.route_counts, EXPECTED_ROUTES)
            self.assertEqual(report.corpus_checksum, EXPECTED_CHECKSUM)
            self.assertEqual(report.model_dimension, 384)
            self.assertEqual(report.distance_metric, "cosine")
        self.assertEqual(self.first.mode, "normal_upsert")
        self.assertEqual(self.second.mode, "normal_upsert")
        self.assertEqual(self.rebuild.mode, "rebuild")
        self.assertEqual(
            self.first.ordered_point_payload_checksum,
            self.second.ordered_point_payload_checksum,
        )
        self.assertEqual(
            self.first.ordered_point_payload_checksum,
            self.rebuild.ordered_point_payload_checksum,
        )

    def test_collection_vector_config_payloads_and_no_duplicates(self) -> None:
        client = QdrantClient(path=str(self.qdrant_path))
        try:
            info = client.get_collection("missiondesk_chunks")
            vectors = info.config.params.vectors
            self.assertIsInstance(vectors, models.VectorParams)
            self.assertEqual(vectors.size, 384)
            self.assertEqual(vectors.distance, models.Distance.COSINE)
            points, _ = client.scroll(
                "missiondesk_chunks", limit=100, with_payload=True
            )
        finally:
            client.close()
        self.assertEqual(len(points), 38)
        self.assertEqual(len({str(point.id) for point in points}), 38)
        self.assertEqual(
            len({str(point.payload["chunk_id"]) for point in points}), 38
        )
        self.assertEqual(
            {str(point.id) for point in points},
            {stable_point_id(str(point.payload["chunk_id"])) for point in points},
        )
        required = {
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
            "embedding_model",
            "vector_dimension",
            "distance_metric",
            "corpus_checksum",
        }
        self.assertTrue(all(required <= set(point.payload) for point in points))

    def test_rebuild_preserves_unrelated_collection(self) -> None:
        client = QdrantClient(path=str(self.qdrant_path))
        try:
            self.assertTrue(client.collection_exists("unrelated_collection"))
            self.assertEqual(client.get_collection("unrelated_collection").points_count, 0)
        finally:
            client.close()

    def test_mismatched_collection_requires_rebuild(self) -> None:
        path = self.root / "mismatch" / "qdrant"
        path.mkdir(parents=True)
        client = QdrantClient(path=str(path))
        try:
            client.create_collection(
                "missiondesk_chunks",
                vectors_config=models.VectorParams(
                    size=2, distance=models.Distance.DOT
                ),
            )
        finally:
            client.close()
        with self.assertRaisesRegex(RuntimeError, "--rebuild"):
            build_vector_index(
                self.database,
                qdrant_path=path,
                cache_dir=self.cache,
                embedder=DeterministicEmbedder(),
            )
        client = QdrantClient(path=str(path))
        try:
            self.assertEqual(client.get_collection("missiondesk_chunks").points_count, 0)
        finally:
            client.close()

    def test_mismatched_corpus_metadata_requires_rebuild(self) -> None:
        path = self.root / "mismatched corpus" / "qdrant"
        path.mkdir(parents=True)
        client = QdrantClient(path=str(path))
        try:
            client.create_collection(
                "missiondesk_chunks",
                vectors_config=models.VectorParams(
                    size=384, distance=models.Distance.COSINE
                ),
                metadata={
                    "missiondesk_index": True,
                    "embedding_model": DEFAULT_EMBEDDING_MODEL,
                    "vector_dimension": 384,
                    "distance_metric": "cosine",
                    "corpus_checksum": "0" * 64,
                },
            )
        finally:
            client.close()
        with self.assertRaisesRegex(RuntimeError, "corpus_checksum.*--rebuild"):
            build_vector_index(
                self.database,
                qdrant_path=path,
                cache_dir=self.cache,
                embedder=DeterministicEmbedder(),
            )
        client = QdrantClient(path=str(path))
        try:
            self.assertEqual(client.get_collection("missiondesk_chunks").points_count, 0)
        finally:
            client.close()

    def test_missing_duckdb_is_actionable(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "missiondesk.ingestion"):
            build_vector_index(
                self.root / "missing" / "missiondesk.duckdb",
                qdrant_path=self.root / "never-created",
                embedder=DeterministicEmbedder(),
            )
        self.assertFalse((self.root / "never-created").exists())


if __name__ == "__main__":
    unittest.main()
