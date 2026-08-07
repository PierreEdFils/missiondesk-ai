from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock

from missiondesk.config import PROJECT_ROOT, Settings
from missiondesk.hybrid_retrieval import HybridKnowledgeRepository
from missiondesk.knowledge import KnowledgeRepository
from missiondesk.models import Intent, KnowledgeDocument, Language, RetrievedDocument
from missiondesk.service import MissionDeskService


def make_doc(
    doc_id: str,
    chunk_id: str,
    language: Language = Language.ENGLISH,
    intent: Intent = Intent.VOLUNTEERING,
) -> KnowledgeDocument:
    return KnowledgeDocument(
        document_id=doc_id,
        chunk_id=chunk_id,
        title=f"Title {doc_id}",
        language=language,
        intent=intent,
        content=f"Content for {doc_id}",
        source_url="https://example.org/test",
        source_type="policy",
        effective_date="2026-01-01",
        last_updated="2026-01-01",
        content_checksum="checksum",
        paired_document_id=None,
        publication_status="current",
    )


class FakeRepository:
    def __init__(self, search_results: list[RetrievedDocument]):
        self.search_results = search_results
        self.closed = False

    def search(
        self,
        query: str,
        language: Language,
        intent: Intent,
        top_k: int = 3,
    ) -> list[RetrievedDocument]:
        filtered = [r for r in self.search_results if r.document.language == language]
        return filtered[:top_k]

    def close(self) -> None:
        self.closed = True


class HybridRetrievalTests(unittest.TestCase):
    def test_rrf_calculation_and_fused_ranking(self) -> None:
        doc_a = make_doc("doc-A", "doc-A::chunk-001")
        doc_b = make_doc("doc-B", "doc-B::chunk-001")
        doc_c = make_doc("doc-C", "doc-C::chunk-001")

        # Lexical ranks: doc-A (rank 1), doc-B (rank 2)
        lexical_results = [
            RetrievedDocument(document=doc_a, score=10.0),
            RetrievedDocument(document=doc_b, score=5.0),
        ]
        # Vector ranks: doc-C (rank 1), doc-A (rank 2)
        vector_results = [
            RetrievedDocument(document=doc_c, score=0.9),
            RetrievedDocument(document=doc_a, score=0.8),
        ]

        lexical_repo = FakeRepository(lexical_results)
        vector_repo = FakeRepository(vector_results)
        hybrid_repo = HybridKnowledgeRepository(lexical_repo, vector_repo)

        # Expected scores (k=60):
        # doc-A (lexical rank 1, vector rank 2): 1/(60+1) + 1/(60+2) = 1/61 + 1/62 = 0.01639344 + 0.01612903 = 0.032522
        # doc-C (lexical absent, vector rank 1): 1/(60+1) = 1/61 = 0.016393
        # doc-B (lexical rank 2, vector absent): 1/(60+2) = 1/62 = 0.016129

        results = hybrid_repo.search(
            "test query", Language.ENGLISH, Intent.VOLUNTEERING, top_k=3
        )

        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].document.document_id, "doc-A")
        self.assertAlmostEqual(results[0].score, 0.032522, places=6)

        self.assertEqual(results[1].document.document_id, "doc-C")
        self.assertAlmostEqual(results[1].score, 0.016393, places=6)

        self.assertEqual(results[2].document.document_id, "doc-B")
        self.assertAlmostEqual(results[2].score, 0.016129, places=6)

    def test_document_identity_chunk_selection(self) -> None:
        # Lexical yields chunk-001, Vector yields chunk-002 for doc-A
        chunk_1 = make_doc("doc-A", "doc-A::chunk-001")
        chunk_2 = make_doc("doc-A", "doc-A::chunk-002")

        # Lexical has doc-A at rank 2
        lexical_results = [
            RetrievedDocument(document=make_doc("other", "other::chunk-001"), score=10.0),
            RetrievedDocument(document=chunk_1, score=5.0),
        ]
        # Vector has doc-A at rank 1
        vector_results = [
            RetrievedDocument(document=chunk_2, score=0.9),
        ]

        # Vector rank (1) is better than lexical rank (2), so we expect chunk_2 (chunk-002) to represent doc-A
        lexical_repo = FakeRepository(lexical_results)
        vector_repo = FakeRepository(vector_results)
        hybrid_repo = HybridKnowledgeRepository(lexical_repo, vector_repo)

        results = hybrid_repo.search(
            "test query", Language.ENGLISH, Intent.VOLUNTEERING, top_k=2
        )
        # doc-A should be one of the top documents
        doc_a_results = [r for r in results if r.document.document_id == "doc-A"]
        self.assertEqual(len(doc_a_results), 1)
        self.assertEqual(doc_a_results[0].document.chunk_id, "doc-A::chunk-002")

    def test_deterministic_tie_breaking(self) -> None:
        # doc-B and doc-A both appear only in Vector at rank 1
        # Their RRF scores are equal (1/61).
        # Sorted by chunk_id ascending: doc-A::chunk-001 < doc-B::chunk-001
        doc_a = make_doc("doc-A", "doc-A::chunk-001")
        doc_b = make_doc("doc-B", "doc-B::chunk-001")

        vector_results = [
            RetrievedDocument(document=doc_b, score=0.9),
            RetrievedDocument(document=doc_a, score=0.8),
        ]

        lexical_repo = FakeRepository([])
        vector_repo = FakeRepository(vector_results)
        hybrid_repo = HybridKnowledgeRepository(lexical_repo, vector_repo)

        # Vector rank 1: doc-b (score = 1/61)
        # Vector rank 2: doc-a (score = 1/62) - wait, if they have different ranks, scores are not equal.
        # Let's mock results such that doc-a is rank 1 in lexical only (score = 1/61) and doc-b is rank 1 in vector only (score = 1/61).
        # They will both have RRF score = 1/61.
        lex_results = [RetrievedDocument(document=doc_b, score=10.0)]
        vec_results = [RetrievedDocument(document=doc_a, score=0.9)]

        lexical_repo = FakeRepository(lex_results)
        vector_repo = FakeRepository(vec_results)
        hybrid_repo = HybridKnowledgeRepository(lexical_repo, vector_repo)

        results = hybrid_repo.search(
            "test query", Language.ENGLISH, Intent.VOLUNTEERING, top_k=2
        )
        self.assertEqual(len(results), 2)
        # Both have same score 1/61 (~0.016393)
        self.assertAlmostEqual(results[0].score, results[1].score, places=6)
        # Tie breaker chunk_id: "doc-A::chunk-001" < "doc-B::chunk-001", so doc-A must be first
        self.assertEqual(results[0].document.document_id, "doc-A")
        self.assertEqual(results[1].document.document_id, "doc-B")

    def test_top_k_limiting(self) -> None:
        doc_a = make_doc("doc-A", "doc-A::chunk-001")
        doc_b = make_doc("doc-B", "doc-B::chunk-001")
        doc_c = make_doc("doc-C", "doc-C::chunk-001")

        lex_results = [
            RetrievedDocument(document=doc_a, score=10.0),
            RetrievedDocument(document=doc_b, score=5.0),
            RetrievedDocument(document=doc_c, score=2.0),
        ]

        lexical_repo = FakeRepository(lex_results)
        vector_repo = FakeRepository([])
        hybrid_repo = HybridKnowledgeRepository(lexical_repo, vector_repo)

        results = hybrid_repo.search(
            "test query", Language.ENGLISH, Intent.VOLUNTEERING, top_k=2
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].document.document_id, "doc-A")
        self.assertEqual(results[1].document.document_id, "doc-B")

    def test_bilingual_paths_english_and_french(self) -> None:
        doc_en = make_doc("doc-EN", "doc-EN::chunk-001", language=Language.ENGLISH)
        doc_fr = make_doc("doc-FR", "doc-FR::chunk-001", language=Language.FRENCH)

        lexical_repo = FakeRepository([RetrievedDocument(document=doc_en, score=10.0)])
        vector_repo = FakeRepository([RetrievedDocument(document=doc_fr, score=0.9)])
        hybrid_repo = HybridKnowledgeRepository(lexical_repo, vector_repo)

        # English query path
        en_results = hybrid_repo.search(
            "english query", Language.ENGLISH, Intent.VOLUNTEERING, top_k=1
        )
        self.assertEqual(len(en_results), 1)
        self.assertEqual(en_results[0].document.language, Language.ENGLISH)

        # French query path
        fr_results = hybrid_repo.search(
            "french query", Language.FRENCH, Intent.VOLUNTEERING, top_k=1
        )
        self.assertEqual(len(fr_results), 1)
        self.assertEqual(fr_results[0].document.language, Language.FRENCH)

    def test_service_integration_with_hybrid_backend(self) -> None:
        # Verify that MissionDeskService handles hybrid backend correctly
        settings = Settings(
            openai_api_key=None,
            openai_model="unused",
            app_mode="mock",
            top_k=3,
            knowledge_base_path=PROJECT_ROOT / "data" / "processed" / "knowledge_chunks.json",
            retrieval_backend="hybrid",
        )

        doc_a = make_doc("vol-en-001", "vol-en-001::chunk-001")
        lexical_repo = FakeRepository([RetrievedDocument(document=doc_a, score=10.0)])
        vector_repo = FakeRepository([RetrievedDocument(document=doc_a, score=0.9)])
        hybrid_repo = HybridKnowledgeRepository(lexical_repo, vector_repo)

        service = MissionDeskService(settings=settings, repository=hybrid_repo)
        response = service.handle("I would like to volunteer. How do I apply?")

        self.assertEqual(response.retrieval_backend, "hybrid")
        self.assertEqual(response.mode, "mock")
        self.assertFalse(response.escalation_required)
        self.assertEqual(response.citations[0].id, "vol-en-001")

    def test_close_closes_both_repositories(self) -> None:
        lexical_repo = FakeRepository([])
        vector_repo = FakeRepository([])
        hybrid_repo = HybridKnowledgeRepository(lexical_repo, vector_repo)
        hybrid_repo.close()
        self.assertTrue(lexical_repo.closed)
        self.assertTrue(vector_repo.closed)

    def test_existing_bm25_backend_resolves_correctly(self) -> None:
        settings = Settings(
            openai_api_key=None,
            openai_model="unused",
            app_mode="mock",
            top_k=3,
            knowledge_base_path=PROJECT_ROOT / "data" / "processed" / "knowledge_chunks.json",
            retrieval_backend="bm25",
        )
        service = MissionDeskService(settings=settings)
        self.assertIsInstance(service.repository, KnowledgeRepository)
        service.close()

    def test_existing_vector_backend_resolves_correctly(self) -> None:
        settings = Settings(
            openai_api_key=None,
            openai_model="unused",
            app_mode="mock",
            top_k=3,
            knowledge_base_path=PROJECT_ROOT / "data" / "processed" / "knowledge_chunks.json",
            retrieval_backend="vector",
        )
        with unittest.mock.patch("missiondesk.vector_retrieval.VectorKnowledgeRepository") as MockVectorRepo:
            service = MissionDeskService(settings=settings)
            self.assertEqual(service.repository, MockVectorRepo.return_value)
            service.close()


if __name__ == "__main__":
    unittest.main()
