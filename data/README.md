# Synthetic bilingual corpus

MissionDesk uses a fully fictional corpus so the public project can demonstrate nonprofit
retrieval without exposing client records, internal documents, health information, or material
owned by a real organization. Names, policies, dates, and scenarios are original examples; every
source URL is under `example.org` and is intentionally non-operational.

## Contents and coverage

The raw corpus is in `data/raw/source_documents.json`. It contains 30 source documents: 15 English
and 15 French. Each of the five MissionDesk routes has six documents, split evenly across the two
languages. English/French counterparts are linked with `paired_document_id`. The corpus includes
current service information as well as explicitly marked `outdated` and `review_only` records for
testing abstention and conflict handling.

The generated retrieval artifact is `data/processed/knowledge_chunks.json`. With the project
defaults (100 words and 20 words of overlap), it contains 38 chunks. Four source documents span
multiple chunks, so the checked-in artifact exercises the configured overlap. The application
retrieves only records whose `publication_status` is `current`.

## Schema

Both source records and processed chunks carry these fields:

| Field | Purpose |
|---|---|
| `document_id` | Stable, unique source identifier used in citations and evaluation |
| `chunk_id` | Stable source/chunk identifier; processed IDs end in `::chunk-NNN` |
| `language` | `en` or `fr` |
| `route` | One of the five application route values |
| `title`, `text` | Display title and retrievable content |
| `source_url` | Fictional `https://example.org/` provenance URL |
| `source_type` | `faq`, `policy`, `procedure`, or `service_page` |
| `effective_date`, `last_updated` | ISO dates for currency checks |
| `content_checksum` | SHA-256 of the UTF-8 `text` value |
| `paired_document_id` | Related source in the other language, when applicable |
| `publication_status` | `current`, `outdated`, or `review_only`; controls retrieval eligibility |

## Deterministic chunking

Chunking splits on whitespace in `document_id` order. Short documents remain whole. Longer
documents use a fixed word window and overlap. Chunk IDs combine the document ID with a zero-padded
sequence number, and every chunk receives a checksum of its exact text. JSON key order, indentation,
Unicode encoding, record order, and final newline are fixed, so unchanged runs are byte-stable.

From the repository root, regenerate the processed artifact in PowerShell with:

```powershell
python -m missiondesk.corpus --chunk-size 100 --overlap 20
```

## Queryable local ingestion

The committed JSON files remain the reproducible source and fallback artifacts. dlt performs real
extraction, normalization, and merge loading into a generated DuckDB database with this PowerShell
command:

```powershell
.\.venv\Scripts\python.exe -m missiondesk.ingestion
```

The default destination is `data/runtime/missiondesk.duckdb`, dlt state is isolated under
`data/runtime/dlt_pipelines`, and the `missiondesk_data` dataset contains `source_documents` keyed by
`document_id` and `knowledge_chunks` keyed by `chunk_id`. Repeating the normal command upserts the
same stable records rather than duplicating them. To replace only that generated destination and
this pipeline's state, opt in explicitly:

```powershell
.\.venv\Scripts\python.exe -m missiondesk.ingestion --rebuild
```

Both commands report 30 total/distinct documents, 38 total/distinct chunks, bilingual and route
counts, the ordered checksum, and dlt load identifiers. Use `python -m missiondesk.ingestion --help`
for isolated `--input`, `--database`, `--pipelines-dir`, and `--dataset` paths. Generated databases,
WAL files, and dlt runtime state are ignored; raw and processed JSON stay committed. Telemetry is
disabled and no network service or credential is needed.

## DuckDB-to-Qdrant vector index

`python -m missiondesk.vector_index` reads only the generated DuckDB chunk table in its default
workflow and creates 38 persistent points in the embedded local Qdrant collection
`missiondesk_chunks`. Run ingestion first; a missing DuckDB destination is an error rather than a
silent JSON bypass. `--rebuild` deletes and recreates only that named collection, preserving other
collections, DuckDB, dlt state, and the model cache. Every point retains the complete chunk schema
above plus index metadata, and uses UUIDv5 of `missiondesk:<chunk_id>` for idempotent reruns.

FastEmbed downloads the approximately 0.22 GB public multilingual model on the first uncached run
and thereafter performs local ONNX inference from the ignored `data/runtime/fastembed_cache`.
Generated Qdrant and model files also stay below ignored `data/runtime/`; the raw corpus, processed
JSON, source code, tests, documentation, and lockfile remain tracked.

## Privacy boundary and limitations

Only synthetic material belongs in these files. Never add real intake submissions, personal or
health information, credentials, payment details, private correspondence, or unapproved nonprofit
documents. The corpus is deliberately small, fictional, and not a statement of Canadian legal,
medical, tax, emergency, or accessibility requirements. Paired documents are natural-language
counterparts rather than literal translations. Dates and policies exist for retrieval testing and
must not be used for real-world decisions.
