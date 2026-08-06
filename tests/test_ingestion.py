from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import duckdb

from missiondesk.config import DEFAULT_KNOWLEDGE_JSON_PATH, PROJECT_ROOT
from missiondesk.ingestion import DEFAULT_DATASET, PIPELINE_NAME, ingest
from missiondesk.knowledge import KnowledgeRepository
from missiondesk.models import KnowledgeDocument


RAW_PATH = PROJECT_ROOT / "data" / "raw" / "source_documents.json"
EXPECTED_CHECKSUM = "cd16fd09913c304bd5dc7ecc893d238e28cf6e30699e455c4e1e2bde6d9b1e9f"
EXPECTED_COLUMNS = {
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
}


class IngestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary_directory = tempfile.TemporaryDirectory(prefix="missiondesk ingestion ")
        cls.root = Path(cls.temporary_directory.name)
        cls.database = cls.root / "path with spaces" / "missiondesk.duckdb"
        cls.pipelines = cls.root / "path with spaces" / "dlt pipelines"
        cls.first = ingest(RAW_PATH, cls.database, cls.pipelines, DEFAULT_DATASET)
        cls.second = ingest(RAW_PATH, cls.database, cls.pipelines, DEFAULT_DATASET)

        cls.rebuild_database = cls.root / "rebuild output" / "missiondesk.duckdb"
        cls.rebuild_pipelines = cls.root / "rebuild output" / "dlt pipelines"
        ingest(RAW_PATH, cls.rebuild_database, cls.rebuild_pipelines, DEFAULT_DATASET)
        cls.rebuild = ingest(
            RAW_PATH,
            cls.rebuild_database,
            cls.rebuild_pipelines,
            DEFAULT_DATASET,
            rebuild=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary_directory.cleanup()

    def test_first_second_and_rebuild_counts_are_exact(self) -> None:
        for report in (self.first, self.second, self.rebuild):
            self.assertEqual(report.raw_document_count, 30)
            self.assertEqual(report.distinct_document_id_count, 30)
            self.assertEqual(report.processed_chunk_count, 38)
            self.assertEqual(report.distinct_chunk_id_count, 38)
            self.assertEqual(report.ordered_corpus_checksum, EXPECTED_CHECKSUM)
            self.assertEqual(report.dlt_load_status, "completed")
            self.assertTrue(report.dlt_load_ids)
        self.assertEqual(self.first.mode, "merge")
        self.assertEqual(self.second.mode, "merge")
        self.assertEqual(self.rebuild.mode, "rebuild")

    def test_merge_primary_keys_prevent_duplicate_logical_rows(self) -> None:
        with duckdb.connect(str(self.database), read_only=True) as connection:
            source_counts = connection.execute(
                f'SELECT count(*), count(DISTINCT document_id) '
                f'FROM "{DEFAULT_DATASET}"."source_documents"'
            ).fetchone()
            chunk_counts = connection.execute(
                f'SELECT count(*), count(DISTINCT chunk_id) '
                f'FROM "{DEFAULT_DATASET}"."knowledge_chunks"'
            ).fetchone()
        self.assertEqual(source_counts, (30, 30))
        self.assertEqual(chunk_counts, (38, 38))

    def test_dlt_created_tables_and_expected_columns(self) -> None:
        with duckdb.connect(str(self.database), read_only=True) as connection:
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = ?",
                    [DEFAULT_DATASET],
                ).fetchall()
            }
            source_columns = {
                row[0]
                for row in connection.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = ? AND table_name = 'source_documents'",
                    [DEFAULT_DATASET],
                ).fetchall()
            }
            chunk_columns = {
                row[0]
                for row in connection.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = ? AND table_name = 'knowledge_chunks'",
                    [DEFAULT_DATASET],
                ).fetchall()
            }
        self.assertTrue({"source_documents", "knowledge_chunks"} <= tables)
        self.assertTrue(EXPECTED_COLUMNS <= source_columns)
        self.assertTrue(EXPECTED_COLUMNS <= chunk_columns)

    def test_report_has_bilingual_and_five_route_coverage(self) -> None:
        self.assertEqual(self.second.language_counts, {"en": 15, "fr": 15})
        self.assertEqual(
            self.second.route_counts,
            {
                "events_registration": 6,
                "human_review": 6,
                "membership_donations": 6,
                "services_eligibility": 6,
                "volunteering": 6,
            },
        )
        self.assertEqual(self.second.pipeline_name, PIPELINE_NAME)
        self.assertEqual(self.second.dataset_name, DEFAULT_DATASET)

    def test_malformed_record_is_rejected_without_partial_application_load(self) -> None:
        malformed = json.loads(RAW_PATH.read_text(encoding="utf-8"))
        del malformed[0]["title"]
        malformed_path = self.root / "malformed corpus.json"
        malformed_path.write_text(json.dumps(malformed), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "missing"):
            ingest(malformed_path, self.database, self.pipelines, DEFAULT_DATASET)

        with duckdb.connect(str(self.database), read_only=True) as connection:
            counts = connection.execute(
                f'SELECT (SELECT count(*) FROM "{DEFAULT_DATASET}"."source_documents"), '
                f'(SELECT count(*) FROM "{DEFAULT_DATASET}"."knowledge_chunks")'
            ).fetchone()
        self.assertEqual(counts, (30, 38))

    def test_loader_reads_duckdb_with_stable_model_compatible_ordering(self) -> None:
        repository = KnowledgeRepository.from_duckdb(self.database, DEFAULT_DATASET)
        expected = KnowledgeRepository.from_json(DEFAULT_KNOWLEDGE_JSON_PATH)
        self.assertEqual(repository.documents, expected.documents)
        self.assertTrue(
            all(isinstance(item, KnowledgeDocument) for item in repository.documents)
        )
        self.assertEqual(
            [item.chunk_id for item in repository.documents],
            sorted(item.chunk_id for item in repository.documents),
        )

    def test_loader_falls_back_to_committed_json_when_duckdb_is_absent(self) -> None:
        missing_database = self.root / "missing destination" / "missiondesk.duckdb"
        repository = KnowledgeRepository.from_path(missing_database)
        expected = KnowledgeRepository.from_json(DEFAULT_KNOWLEDGE_JSON_PATH)
        self.assertEqual(repository.documents, expected.documents)
        self.assertFalse(missing_database.exists())

    def test_telemetry_is_disabled_for_dlt_runs(self) -> None:
        self.assertEqual(os.environ["RUNTIME__DLTHUB_TELEMETRY"], "false")
        config = (PROJECT_ROOT / ".dlt" / "config.toml").read_text(encoding="utf-8")
        self.assertIn("dlthub_telemetry = false", config)

    def test_rebuild_refuses_an_unrelated_database(self) -> None:
        unrelated = self.root / "unrelated" / "other.duckdb"
        unrelated.parent.mkdir(parents=True)
        with duckdb.connect(str(unrelated)) as connection:
            connection.execute("CREATE TABLE unrelated_record(id INTEGER)")
        with self.assertRaisesRegex(ValueError, "Refusing to rebuild unrelated"):
            ingest(
                RAW_PATH,
                unrelated,
                self.root / "unrelated" / "dlt pipelines",
                DEFAULT_DATASET,
                rebuild=True,
            )
        with duckdb.connect(str(unrelated), read_only=True) as connection:
            tables = connection.execute(
                "SELECT table_name FROM information_schema.tables"
            ).fetchall()
        self.assertIn(("unrelated_record",), tables)


if __name__ == "__main__":
    unittest.main()
