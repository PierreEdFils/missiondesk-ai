"""Validate source documents and build a deterministic chunk corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .models import Intent, Language


DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "source_documents.json"
DEFAULT_PROCESSED_PATH = (
    PROJECT_ROOT / "data" / "processed" / "knowledge_chunks.json"
)
DEFAULT_CHUNK_SIZE = 100
DEFAULT_OVERLAP = 20
SOURCE_TYPES = {"faq", "policy", "procedure", "service_page"}
PUBLICATION_STATUSES = {"current", "outdated", "review_only"}
REQUIRED_FIELDS = {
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


def text_checksum(text: str) -> str:
    """Return the stable SHA-256 checksum used by source and chunk records."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_source_documents(
    documents: list[dict[str, Any]], *, allow_empty_checksums: bool = False
) -> None:
    """Validate the publishable raw-document contract."""
    if not documents:
        raise ValueError("The source corpus cannot be empty.")

    document_ids: set[str] = set()
    chunk_ids: set[str] = set()
    for index, document in enumerate(documents):
        missing = REQUIRED_FIELDS - document.keys()
        if missing:
            raise ValueError(f"Source record {index} is missing: {sorted(missing)}")
        document_id = document["document_id"]
        chunk_id = document["chunk_id"]
        if document_id in document_ids:
            raise ValueError(f"Duplicate document_id: {document_id}")
        if chunk_id in chunk_ids:
            raise ValueError(f"Duplicate source chunk_id: {chunk_id}")
        document_ids.add(document_id)
        chunk_ids.add(chunk_id)

        Language(document["language"])
        Intent(document["route"])
        if document["source_type"] not in SOURCE_TYPES:
            raise ValueError(f"Invalid source_type for {document_id}")
        if document["publication_status"] not in PUBLICATION_STATUSES:
            raise ValueError(f"Invalid publication_status for {document_id}")
        if not document["source_url"].startswith("https://example.org/"):
            raise ValueError(f"Unsafe source_url for {document_id}")
        expected_checksum = text_checksum(document["text"])
        if document["content_checksum"] != expected_checksum and not (
            allow_empty_checksums and not document["content_checksum"]
        ):
            raise ValueError(f"Invalid content_checksum for {document_id}")

    for document in documents:
        paired_id = document["paired_document_id"]
        if paired_id is not None and paired_id not in document_ids:
            raise ValueError(f"Unknown paired_document_id: {paired_id}")


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text on words with deterministic overlap."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size.")

    words = text.split()
    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
        if start + chunk_size >= len(words):
            break
    return chunks


def build_chunks(
    documents: list[dict[str, Any]], chunk_size: int, overlap: int
) -> list[dict[str, Any]]:
    """Build ordered chunks while preserving source metadata."""
    validate_source_documents(documents)
    chunks: list[dict[str, Any]] = []
    for document in sorted(documents, key=lambda item: item["document_id"]):
        for index, text in enumerate(
            chunk_text(document["text"], chunk_size, overlap), start=1
        ):
            chunks.append(
                {
                    "document_id": document["document_id"],
                    "chunk_id": f"{document['document_id']}::chunk-{index:03d}",
                    "language": document["language"],
                    "route": document["route"],
                    "title": document["title"],
                    "text": text,
                    "source_url": document["source_url"],
                    "source_type": document["source_type"],
                    "effective_date": document["effective_date"],
                    "last_updated": document["last_updated"],
                    "content_checksum": text_checksum(text),
                    "paired_document_id": document["paired_document_id"],
                    "publication_status": document["publication_status"],
                }
            )
    return chunks


def _read_json(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(
        isinstance(item, dict) for item in payload
    ):
        raise ValueError(f"Expected a JSON array of objects in {path}")
    return payload


def _write_json(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(records, ensure_ascii=False, indent=2) + "\n"
    path.write_text(payload, encoding="utf-8", newline="\n")


def regenerate(
    raw_path: Path = DEFAULT_RAW_PATH,
    processed_path: Path = DEFAULT_PROCESSED_PATH,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[dict[str, Any]]:
    documents = _read_json(raw_path)
    chunks = build_chunks(documents, chunk_size, overlap)
    _write_json(processed_path, chunks)
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_PROCESSED_PATH)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument(
        "--refresh-source-checksums",
        action="store_true",
        help="Populate source checksums before processing (maintainer use).",
    )
    args = parser.parse_args()

    if args.refresh_source_checksums:
        documents = _read_json(args.input)
        validate_source_documents(documents, allow_empty_checksums=True)
        for document in documents:
            document["content_checksum"] = text_checksum(document["text"])
        _write_json(args.input, documents)

    chunks = regenerate(args.input, args.output, args.chunk_size, args.overlap)
    print(
        f"Wrote {len(chunks)} chunks from {len({item['document_id'] for item in chunks})} "
        f"documents to {args.output} (size={args.chunk_size}, overlap={args.overlap})."
    )


if __name__ == "__main__":
    main()
