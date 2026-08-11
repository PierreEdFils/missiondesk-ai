"""Configuration with safe local environment-file loading."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(
    os.getenv("MISSIONDESK_PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
).resolve()
PLACEHOLDER_MARKERS = ("your_", "replace_me", "placeholder", "sk-your")
DEFAULT_KNOWLEDGE_DATABASE_PATH = PROJECT_ROOT / "data" / "runtime" / "missiondesk.duckdb"
DEFAULT_KNOWLEDGE_JSON_PATH = PROJECT_ROOT / "data" / "processed" / "knowledge_chunks.json"
DEFAULT_QDRANT_PATH = PROJECT_ROOT / "data" / "runtime" / "qdrant"
DEFAULT_EMBEDDING_CACHE_PATH = PROJECT_ROOT / "data" / "runtime" / "fastembed_cache"
DEFAULT_VECTOR_COLLECTION = "missiondesk_chunks"
DEFAULT_RETRIEVAL_BACKEND = "vector"
DEFAULT_QUERY_REWRITING_ENABLED = False
DEFAULT_RERANKING_ENABLED = False
DEFAULT_RERANK_CANDIDATE_DEPTH = 12
DEFAULT_EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


def _load_env_file(path: Path) -> None:
    """Load simple KEY=VALUE entries without printing or overriding secrets."""
    if not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"").strip("'")
        if key:
            os.environ.setdefault(key, value)


def _has_usable_key(value: str | None) -> bool:
    if not value or len(value.strip()) < 20:
        return False
    lowered = value.lower()
    return not any(marker in lowered for marker in PLACEHOLDER_MARKERS)


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    openai_model: str
    app_mode: str
    top_k: int
    knowledge_base_path: Path
    retrieval_backend: str = DEFAULT_RETRIEVAL_BACKEND
    qdrant_path: Path = DEFAULT_QDRANT_PATH
    vector_collection: str = DEFAULT_VECTOR_COLLECTION
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_cache_dir: Path = DEFAULT_EMBEDDING_CACHE_PATH
    query_rewriting_enabled: bool = DEFAULT_QUERY_REWRITING_ENABLED
    reranking_enabled: bool = DEFAULT_RERANKING_ENABLED
    rerank_candidate_depth: int = DEFAULT_RERANK_CANDIDATE_DEPTH
    monitoring_enabled: bool = False
    database_url: str | None = None
    monitoring_dashboard_demo: bool = False

    @property
    def use_live_api(self) -> bool:
        if self.app_mode == "mock":
            return False
        if self.app_mode == "live" and not _has_usable_key(self.openai_api_key):
            raise RuntimeError(
                "MISSIONDESK_MODE is 'live', but OPENAI_API_KEY is missing or still a placeholder."
            )
        return _has_usable_key(self.openai_api_key)

    @property
    def resolved_mode(self) -> str:
        return "live" if self.use_live_api else "mock"

    @classmethod
    def from_env(cls) -> "Settings":
        _load_env_file(PROJECT_ROOT / ".env.local")
        _load_env_file(PROJECT_ROOT / ".env")

        configured_knowledge_path = os.getenv(
            "KNOWLEDGE_BASE_PATH", "data/runtime/missiondesk.duckdb"
        )
        if configured_knowledge_path.replace("\\", "/") == "data/knowledge_base.json":
            configured_knowledge_path = "data/processed/knowledge_chunks.json"
        knowledge_path = Path(configured_knowledge_path)
        if not knowledge_path.is_absolute():
            knowledge_path = PROJECT_ROOT / knowledge_path

        app_mode = os.getenv("MISSIONDESK_MODE", "auto").strip().lower()
        if app_mode not in {"auto", "mock", "live"}:
            raise ValueError("MISSIONDESK_MODE must be auto, mock, or live.")

        retrieval_backend = os.getenv(
            "RETRIEVAL_BACKEND", DEFAULT_RETRIEVAL_BACKEND
        ).strip().lower()
        if retrieval_backend not in {"bm25", "vector", "hybrid"}:
            raise ValueError("RETRIEVAL_BACKEND must be bm25, vector, or hybrid.")

        def resolve_path(variable: str, default: Path) -> Path:
            value = Path(os.getenv(variable, str(default)))
            return value if value.is_absolute() else PROJECT_ROOT / value

        def parse_bool(variable: str, default: bool) -> bool:
            value = os.getenv(variable)
            if value is None:
                return default
            normalized = value.strip().lower()
            if normalized in {"1", "true", "yes", "on"}:
                return True
            if normalized in {"0", "false", "no", "off"}:
                return False
            raise ValueError(f"{variable} must be true or false.")

        return cls(
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-5.6-luna"),
            app_mode=app_mode,
            top_k=max(1, int(os.getenv("TOP_K", "3"))),
            knowledge_base_path=knowledge_path,
            retrieval_backend=retrieval_backend,
            qdrant_path=resolve_path("QDRANT_PATH", DEFAULT_QDRANT_PATH),
            vector_collection=os.getenv(
                "QDRANT_COLLECTION", DEFAULT_VECTOR_COLLECTION
            ).strip(),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
            ).strip(),
            embedding_cache_dir=resolve_path(
                "FASTEMBED_CACHE_DIR", DEFAULT_EMBEDDING_CACHE_PATH
            ),
            query_rewriting_enabled=parse_bool(
                "QUERY_REWRITING_ENABLED", DEFAULT_QUERY_REWRITING_ENABLED
            ),
            reranking_enabled=parse_bool(
                "RERANKING_ENABLED", DEFAULT_RERANKING_ENABLED
            ),
            rerank_candidate_depth=max(
                2,
                int(
                    os.getenv(
                        "RERANK_CANDIDATE_DEPTH",
                        str(DEFAULT_RERANK_CANDIDATE_DEPTH),
                    )
                ),
            ),
            monitoring_enabled=parse_bool("MONITORING_ENABLED", False),
            database_url=os.getenv("DATABASE_URL") or None,
            monitoring_dashboard_demo=parse_bool(
                "MONITORING_DASHBOARD_DEMO", False
            ),
        )
