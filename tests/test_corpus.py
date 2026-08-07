from __future__ import annotations

import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from missiondesk.config import (
    DEFAULT_KNOWLEDGE_DATABASE_PATH,
    PROJECT_ROOT,
    Settings,
)
from missiondesk.corpus import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    REQUIRED_FIELDS,
    build_chunks,
    regenerate,
    text_checksum,
    validate_source_documents,
)
from missiondesk.knowledge import KnowledgeRepository
from missiondesk.models import Intent, Language


RAW_PATH = PROJECT_ROOT / "data" / "raw" / "source_documents.json"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "knowledge_chunks.json"


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sources = json.loads(RAW_PATH.read_text(encoding="utf-8"))
        cls.chunks = json.loads(PROCESSED_PATH.read_text(encoding="utf-8"))

    def test_source_schema_and_required_metadata(self) -> None:
        validate_source_documents(self.sources)
        for record in self.sources + self.chunks:
            self.assertTrue(REQUIRED_FIELDS <= record.keys())
            self.assertEqual(record["content_checksum"], text_checksum(record["text"]))

    def test_corpus_minimums_languages_routes_and_unique_ids(self) -> None:
        self.assertEqual(len(self.sources), 30)
        counts = Counter(item["language"] for item in self.sources)
        self.assertEqual(counts, Counter({"en": 15, "fr": 15}))
        self.assertEqual(set(counts), {language.value for language in Language})
        route_counts = Counter(item["route"] for item in self.sources)
        self.assertEqual(set(route_counts), {intent.value for intent in Intent})
        self.assertTrue(all(count == 6 for count in route_counts.values()))
        self.assertEqual(
            len({item["document_id"] for item in self.sources}), len(self.sources)
        )
        self.assertEqual(
            len({item["chunk_id"] for item in self.chunks}), len(self.chunks)
        )

    def test_source_urls_are_fictional_and_pairs_are_reciprocal(self) -> None:
        by_id = {item["document_id"]: item for item in self.sources}
        for item in self.sources:
            self.assertTrue(item["source_url"].startswith("https://example.org/"))
            paired = by_id[item["paired_document_id"]]
            self.assertEqual(paired["paired_document_id"], item["document_id"])
            self.assertNotEqual(paired["language"], item["language"])

    def test_processed_artifact_matches_default_generation(self) -> None:
        expected = build_chunks(self.sources, DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP)
        self.assertEqual(self.chunks, expected)
        self.assertEqual(
            [item["chunk_id"] for item in self.chunks],
            sorted(item["chunk_id"] for item in self.chunks),
        )

    def test_real_corpus_has_multiple_chunks_with_configured_overlap(self) -> None:
        chunks_by_document: dict[str, list[dict[str, str]]] = {}
        for chunk in self.chunks:
            chunks_by_document.setdefault(chunk["document_id"], []).append(chunk)

        multi_chunk_documents = {
            document_id: chunks
            for document_id, chunks in chunks_by_document.items()
            if len(chunks) > 1
        }
        self.assertGreaterEqual(len(multi_chunk_documents), 4)
        real_chunks = multi_chunk_documents["vol-en-001"]
        for current, following in zip(real_chunks, real_chunks[1:]):
            self.assertEqual(
                current["text"].split()[-DEFAULT_OVERLAP:],
                following["text"].split()[:DEFAULT_OVERLAP],
            )

    def test_repeated_generation_is_byte_stable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "chunks.json"
            first = regenerate(RAW_PATH, output, DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP)
            first_bytes = output.read_bytes()
            second = regenerate(RAW_PATH, output, DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP)
            self.assertEqual(first, second)
            self.assertEqual(first_bytes, output.read_bytes())

    def test_chunk_size_and_overlap_are_configurable(self) -> None:
        sample = [dict(self.sources[0], text=" ".join(f"w{n}" for n in range(12)))]
        sample[0]["paired_document_id"] = None
        sample[0]["content_checksum"] = text_checksum(sample[0]["text"])
        chunks = build_chunks(sample, chunk_size=5, overlap=2)
        self.assertEqual([len(item["text"].split()) for item in chunks], [5, 5, 5, 3])
        self.assertEqual(chunks[0]["text"].split()[-2:], chunks[1]["text"].split()[:2])

    def test_stable_ids_and_checksums_change_only_with_content(self) -> None:
        sample = dict(self.sources[0], paired_document_id=None)
        original = build_chunks([sample], chunk_size=20, overlap=4)
        repeated = build_chunks([sample], chunk_size=20, overlap=4)
        self.assertEqual(
            [(item["chunk_id"], item["content_checksum"]) for item in original],
            [(item["chunk_id"], item["content_checksum"]) for item in repeated],
        )
        changed_source = dict(sample, text=f"{sample['text']} changed")
        changed_source["content_checksum"] = text_checksum(changed_source["text"])
        changed = build_chunks([changed_source], chunk_size=20, overlap=4)
        self.assertEqual(
            [item["chunk_id"] for item in original],
            [item["chunk_id"] for item in changed],
        )
        self.assertNotEqual(
            [item["content_checksum"] for item in original],
            [item["content_checksum"] for item in changed],
        )

    def test_application_loader_reads_processed_chunks(self) -> None:
        repository = KnowledgeRepository.from_json(PROCESSED_PATH)
        self.assertEqual(len(repository.documents), len(self.chunks))
        result = repository.search(
            "How do I apply to volunteer?",
            Language.ENGLISH,
            Intent.VOLUNTEERING,
        )
        self.assertTrue(result)
        self.assertEqual(result[0].document.document_id, "vol-en-001")
        self.assertTrue(result[0].document.chunk_id.startswith("vol-en-001::chunk-"))
        self.assertEqual(
            len({item.document.document_id for item in result}), len(result)
        )

    def test_legacy_default_path_migrates_to_processed_corpus(self) -> None:
        with patch.dict(
            os.environ,
            {
                "KNOWLEDGE_BASE_PATH": "data/knowledge_base.json",
                "MISSIONDESK_MODE": "mock",
            },
        ):
            settings = Settings.from_env()
        self.assertEqual(settings.knowledge_base_path, PROCESSED_PATH)

    def test_default_loader_path_targets_generated_duckdb(self) -> None:
        with (
            patch.dict(os.environ, {"MISSIONDESK_MODE": "mock"}, clear=True),
            patch("missiondesk.config._load_env_file"),
        ):
            settings = Settings.from_env()
        self.assertEqual(settings.knowledge_base_path, DEFAULT_KNOWLEDGE_DATABASE_PATH)

    def test_invalid_retrieval_backend_is_rejected(self) -> None:
        with (
            patch.dict(
                os.environ,
                {"MISSIONDESK_MODE": "mock", "RETRIEVAL_BACKEND": "invalid"},
                clear=True,
            ),
            patch("missiondesk.config._load_env_file"),
        ):
            with self.assertRaisesRegex(ValueError, "RETRIEVAL_BACKEND"):
                Settings.from_env()


if __name__ == "__main__":
    unittest.main()
