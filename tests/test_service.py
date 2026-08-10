from __future__ import annotations

import unittest
from pathlib import Path

from missiondesk.config import PROJECT_ROOT, Settings
from missiondesk.models import Intent, Language
from missiondesk.service import MissionDeskService


def mock_settings() -> Settings:
    return Settings(
        openai_api_key="your_openai_api_key_here",
        openai_model="gpt-5.6-luna",
        app_mode="mock",
        top_k=3,
        knowledge_base_path=Path(
            PROJECT_ROOT / "data" / "processed" / "knowledge_chunks.json"
        ),
        retrieval_backend="bm25",
    )


class MissionDeskServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = MissionDeskService(settings=mock_settings())

    def test_offline_mode_never_requires_real_key(self) -> None:
        response = self.service.handle("I would like to volunteer. How do I apply?")
        self.assertEqual(response.mode, "mock")
        self.assertEqual(response.intent, Intent.VOLUNTEERING)
        self.assertEqual(response.language, Language.ENGLISH)
        self.assertFalse(response.escalation_required)
        self.assertEqual(response.citations[0].id, "vol-en-001")
        self.assertIn("[S1]", response.answer)

    def test_french_response_is_grounded(self) -> None:
        response = self.service.handle(
            "Comment puis-je m'inscrire au prochain atelier?"
        )
        self.assertEqual(response.language, Language.FRENCH)
        self.assertEqual(response.intent, Intent.EVENTS_REGISTRATION)
        self.assertEqual(response.citations[0].id, "evt-fr-001")

    def test_unclear_request_escalates(self) -> None:
        response = self.service.handle("Can somebody contact me?")
        self.assertEqual(response.intent, Intent.HUMAN_REVIEW)
        self.assertTrue(response.escalation_required)

    def test_rejects_empty_inquiry(self) -> None:
        with self.assertRaises(ValueError):
            self.service.handle(" ")


if __name__ == "__main__":
    unittest.main()
