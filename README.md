# MissionDesk AI

MissionDesk AI is a bilingual intake and service-routing copilot for Canadian nonprofits and community organizations. It turns English or French inquiries into a classified route, retrieves approved information, drafts a cited response, and escalates sensitive or uncertain cases to a person.

This is an original capstone for the [DataTalksClub LLM Zoomcamp](https://github.com/DataTalksClub/llm-zoomcamp). The repository contains deterministic routing, BM25 and local dense-vector retrieval, a publishable synthetic bilingual corpus with reproducible chunking, offline mock generation, OpenAI Responses API integration, Streamlit UI, evaluation seed set, tests, and Docker configuration.

## Problem

Small nonprofits receive repeated questions through forms and email, often in more than one language. Staff manually identify the request, search scattered pages or PDFs, draft an answer, and decide who should follow up. That work is slow, inconsistent, and risky when the inquiry is sensitive.

MissionDesk narrows the workflow to five routes:

- Services and eligibility
- Events and registration
- Volunteering
- Membership and donations
- Human review

Medical, emergency, privacy, complaint, payment-dispute, unclear, and prompt-injection cases are never resolved automatically.

## Current flow

1. Detect English or French.
2. Classify the inquiry with a deterministic baseline router.
3. Optionally rewrite the query with a conservative same-language deterministic rewriter.
4. Retrieve approved same-language content with the evaluated vector default, BM25, or RRF hybrid search.
5. Optionally rerank a deeper candidate pool with a distinct lexical second-stage score.
6. Draft a cited answer with OpenAI, or use deterministic mock mode without a key.
7. Flag the answer for normal approval or mandatory human review.

## Quick start in Windows WSL

```bash
git clone <YOUR-MISSIONDESK-REPOSITORY-URL>
cd missiondesk-ai
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
cp .env.example .env.local
```

The checked-in placeholder is:

```dotenv
OPENAI_API_KEY=your_openai_api_key_here
```

Leave it unchanged for offline mode. When you are ready to test the live model, replace only the value in `.env.local`. The application automatically switches from `mock` to `live`; `.env.local` is ignored by Git.

Run the tests and baseline evaluation:

```bash
python -m unittest discover -s tests -v
python evaluation/run_baseline.py
```

The selected vector default needs the local synthetic corpus index before the CLI or UI is started:

```bash
python -m missiondesk.ingestion
python -m missiondesk.vector_index
```

Try the command-line flow without spending API credits:

```bash
missiondesk "I would like to volunteer. How do I apply?"
missiondesk "Comment puis-je m'inscrire au prochain atelier?"
```

Start the Streamlit interface:

```bash
streamlit run streamlit_app.py
```

Open `http://localhost:8501`.

## Prompt 9 full Docker Compose stack

The default Compose workflow is a reproducible, offline demonstration and needs no `.env` file or
OpenAI API key:

```bash
docker compose up --build -d
docker compose ps
```

Open MissionDesk at `http://localhost:8501` and the real-data monitoring dashboard at
`http://localhost:8502`. The first startup downloads the pinned public FastEmbed model (about
0.22 GB), so bootstrap can take several minutes. Follow it with `docker compose logs -f bootstrap`.
The application containers always default to `MISSIONDESK_MODE=mock`; no paid OpenAI calls occur.

The four services form this startup chain:

```text
postgres (healthy) -> bootstrap (exit 0) -> app
                                      \--> dashboard
```

- `postgres` uses the pinned `postgres:17.6-bookworm` image, is reachable only on the internal
  Compose network, and stores traces and feedback in `postgres-data`.
- `bootstrap` uses the MissionDesk image and idempotently runs dlt/DuckDB ingestion, builds or
  verifies the embedded Qdrant index, and initializes the PostgreSQL schema. It refuses to succeed
  unless the corpus remains at 30 documents, 38 chunks, and 38 vector points.
- `app` shares `missiondesk-runtime` with bootstrap, preserving DuckDB, Qdrant, dlt state, and the
  FastEmbed cache. It uses Vector retrieval with rewriting and reranking disabled.
- `dashboard` reads PostgreSQL only. Its synthetic demo mode is explicitly disabled in Compose and
  it does not mount or open DuckDB/Qdrant.

The app and dashboard wait for both PostgreSQL health and successful bootstrap completion. Their
health checks use Streamlit's `/_stcore/health` endpoint; PostgreSQL uses `pg_isready`. Host ports can
be changed with `MISSIONDESK_PORT` and `MONITORING_DASHBOARD_PORT`. PostgreSQL intentionally has no
host port; inspect it through `docker compose exec` instead. Compose contains a clearly labelled
development-only password. Override `POSTGRES_DB`, `POSTGRES_USER`, and `POSTGRES_PASSWORD` through
the shell or an untracked `.env` file for anything beyond a disposable local demonstration. Never
reuse the default password in a shared or production environment.

Submit a synthetic English or French inquiry in the app, then inspect privacy-safe records:

```bash
docker compose exec postgres psql -U missiondesk -d missiondesk -c \
  "SELECT trace_id, language, intent, generation_mode, inquiry_char_count, error_status FROM interaction_traces ORDER BY created_at DESC LIMIT 10;"
docker compose exec postgres psql -U missiondesk -d missiondesk -c \
  "SELECT feedback_id, trace_id, rating FROM user_feedback ORDER BY created_at DESC LIMIT 10;"
```

Use the helpful/not-helpful buttons under the answer to exercise the application feedback path. A
second rating for the same trace is rejected by the database uniqueness constraint. The dashboard
then reports these real local rows at `http://localhost:8502`; it never labels them as production
traffic. To check the knowledge-store invariants or safely rerun the complete bootstrap job:

```bash
docker compose exec app python -c "import duckdb; c=duckdb.connect('/app/data/runtime/missiondesk.duckdb', read_only=True); print(c.sql('SELECT count(*) FROM missiondesk_data.source_documents').fetchone()); print(c.sql('SELECT count(*) FROM missiondesk_data.knowledge_chunks').fetchone())"
docker compose run --rm bootstrap
```

Restart and confirm PostgreSQL persistence without deleting either named volume:

```bash
docker compose restart postgres app dashboard
docker compose exec postgres psql -U missiondesk -d missiondesk -c \
  "SELECT count(*) AS persisted_traces FROM interaction_traces;"
```

Stop containers while preserving state with `docker compose down`. For a fully clean rebuild, run
`docker compose down -v` and then `docker compose up --build -d`. **Warning:** `-v` permanently
deletes the local PostgreSQL traces/feedback and all generated DuckDB/Qdrant/model-cache state.

For optional live generation later, use an external secret mechanism and a Compose override that
sets `MISSIONDESK_MODE=live` and injects `OPENAI_API_KEY`; do not add a real key to the Dockerfile,
Compose file, `.env.example`, or Git. Prompt 9 verification deliberately remains in mock mode.

The privacy boundary is unchanged: PostgreSQL stores structured routing, retrieval, generation, and
latency metadata plus inquiry character count, but never raw inquiry text, rendered prompts, API
keys, database credentials, or raw model responses. Monitoring write failures remain isolated from
answer generation. The dashboard shows a credential-free unavailable state if PostgreSQL cannot be
reached. This stack is intended for reproducible local capstone review, not production deployment;
it has one PostgreSQL instance, local embedded retrieval storage, development credentials, and no
TLS, backups, migrations service, or orchestration beyond Compose.

## Safe API configuration

- Keep the real key only in `.env.local` or in the deployment platform's secret manager.
- Never paste a key into Python, a notebook, the README, GitHub issues, screenshots, or demo video.
- Use `MISSIONDESK_MODE=mock` to force offline behavior.
- Use `MISSIONDESK_MODE=live` only when a valid key is configured.
- The live adapter uses the OpenAI Responses API and sets `store=False`.

## Data

The corpus is entirely synthetic because this public project must demonstrate realistic nonprofit
retrieval without exposing client information or reusing a real organization's material. It has 30
source documents (15 English and 15 French), with six documents for each of the five routes. Raw
documents live in `data/raw/source_documents.json`; 100-word windows with 20-word overlap generate
38 ordered records in `data/processed/knowledge_chunks.json`, including four multi-chunk sources.

The full schema, route/language counts, deterministic chunking rules, regeneration command, privacy
boundary, and limitations are documented in [`data/README.md`](data/README.md). All provenance links
use fictional `example.org` URLs. Never publish real intake forms, names, email addresses, health
information, payment details, or internal documents.

## Local ingestion with dlt and DuckDB

MissionDesk uses dlt to extract the validated raw JSON, normalize both resources, and load them into
an in-process DuckDB knowledge store. DuckDB keeps the reviewer workflow local and queryable without
a server. From PowerShell, install the pinned dependencies and run a normal merge:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m missiondesk.ingestion
```

This reads `data/raw/source_documents.json`, writes the ignored
`data/runtime/missiondesk.duckdb`, keeps dlt state under
`data/runtime/dlt_pipelines`, and creates
`missiondesk_data.source_documents` (primary key `document_id`) plus
`missiondesk_data.knowledge_chunks` (primary key `chunk_id`). An unchanged rerun uses dlt merge/upsert
and remains at 30 documents and 38 chunks; dlt's internal load-history tables may gain a load record.
The ordered corpus checksum is
`cd16fd09913c304bd5dc7ecc893d238e28cf6e30699e455c4e1e2bde6d9b1e9f`.

Only an explicit rebuild removes the configured generated database and this pipeline's local state:

```powershell
.\.venv\Scripts\python.exe -m missiondesk.ingestion --rebuild
```

Verify the logical rows without modifying the database:

```powershell
.\.venv\Scripts\python.exe -c "import duckdb; c=duckdb.connect('data/runtime/missiondesk.duckdb', read_only=True); print(c.sql('SELECT count(*), count(DISTINCT document_id) FROM missiondesk_data.source_documents').fetchone()); print(c.sql('SELECT count(*), count(DISTINCT chunk_id) FROM missiondesk_data.knowledge_chunks').fetchone())"
```

dlt telemetry is disabled by `.dlt/config.toml` and by the ingestion runtime before dlt is
initialized. Ingestion uses no API, credentials, or network service. DuckDB files, WAL files, and
repository-local dlt state are generated artifacts and are ignored by Git. The BM25 path prefers
the generated database when present and otherwise falls back safely to the committed
`data/processed/knowledge_chunks.json`, so a clean clone remains runnable. Embeddings and vector
indexing are described below.

## Local bilingual vector retrieval

Dense-vector retrieval matches semantic meaning beyond BM25's exact token overlap. MissionDesk uses
embedded Qdrant through the Python client—there is no Qdrant server or cloud account—and FastEmbed
ONNX inference with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. The Apache-2.0
model supports about 50 languages, including English and French, produces 384-dimensional vectors,
and is approximately 0.22 GB. The first uncached run downloads its public model files; later
embedding and retrieval run locally from `data/runtime/fastembed_cache`. No paid embedding API or
API key is used.

The indexer reads all 38 chunks from `missiondesk_data.knowledge_chunks` in DuckDB, embeds the stable
`<title>\n<chunk text>` representation, and upserts them into the cosine-distance
`missiondesk_chunks` collection at `data/runtime/qdrant`. Point IDs are deterministic UUIDv5 values
derived from `missiondesk:<chunk_id>`. Payloads retain complete source metadata plus the model,
dimension, distance, and corpus checksum. Query-time filters require the detected language, selected
route, and `current` publication status; results are deduplicated to distinct source documents.

Copy-paste PowerShell workflow:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m missiondesk.ingestion
.\.venv\Scripts\python.exe -m missiondesk.vector_index
# Recreate only missiondesk_chunks when configuration or corpus metadata changed:
.\.venv\Scripts\python.exe -m missiondesk.vector_index --rebuild

$env:MISSIONDESK_MODE = "mock"
$env:RETRIEVAL_BACKEND = "vector"
.\.venv\Scripts\missiondesk.exe "I want to contribute my time to the community. Where do I begin?"
.\.venv\Scripts\python.exe evaluation\run_baseline.py --backend vector
```

Vector is the measured default as of the 2026-08-10 retrieval evaluation. Set
`RETRIEVAL_BACKEND=bm25` for the dependency-light lexical path, which neither initializes FastEmbed
nor requires Qdrant or a cached model. A vector selection fails with an actionable indexing command if the local collection is
missing or incompatible; it never silently falls back. Qdrant storage, DuckDB files, dlt state, and
FastEmbed/ONNX caches stay under ignored `data/runtime/`.

## Local bilingual hybrid retrieval

Hybrid retrieval combines lexical BM25 and dense-vector search to capture both exact keyword matches and semantic meaning. MissionDesk uses **Reciprocal Rank Fusion (RRF)** to combine the ranked document candidate sets from the individual retrieval backends.

### Reciprocal Rank Fusion (RRF)
RRF calculates a combined score for each candidate document based on its ranks in the BM25 and Vector search results:
$$\text{RRF\_Score}(d) = \frac{1}{k + rank_{\text{BM25}}(d)} + \frac{1}{k + rank_{\text{Vector}}(d)}$$
where $k$ is a smoothing constant set to `60` and the ranks are 1-based. A document absent from a retriever contributes a score of `0` for that channel. Ties are broken deterministically by chunk ID ascending.

### Selection and Evaluation
Select the retrieval backend using the `RETRIEVAL_BACKEND` environment variable:
* `bm25` (lexical)
* `vector` (evaluated default; dense vector)
* `hybrid` (RRF fused hybrid search)

Run evaluation against any backend by overriding the default via the `--backend` flag:
```bash
python evaluation/run_baseline.py --backend bm25
python evaluation/run_baseline.py --backend vector
python evaluation/run_baseline.py --backend hybrid
```

### Interpreting Hit Rate@3
**Hit Rate@3** measures the percentage of queries for which the top 3 retrieved documents contain at least one of the expected ground truth documents. A Hit Rate@3 of 100% means that for every evaluation query, the system successfully returned a correct source document within its top 3 results.

## Retrieval evaluation

The frozen benchmark in `evaluation/gold_questions.jsonl` contains 60 original synthetic inquiries:
30 English and 30 French, with 12 cases for each of the five routes and 22 tagged special cases
covering safety, ambiguity, outdated or conflicting material, unsupported requests, prompt injection,
privacy, payment disputes, and required abstention. Every gold document ID is validated against the
processed synthetic corpus. Retrieval is evaluated with the expected language and route so ranking is
measured separately from the deterministic language detector and router; gold labels never affect
indexing, candidate scoring, or ordering.

The primary selection metric was Hit Rate@3. Ties were resolved in this predeclared order: MRR,
Hit Rate@1, Hit Rate@5, then operational simplicity, expected latency, and reliability. Results measured
on 2026-08-10 were:

| Backend | Hit@1 | Hit@3 | Hit@5 | MRR | EN Hit@3 | FR Hit@3 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.800 | 1.000 | 1.000 | 0.897 | 1.000 | 1.000 |
| Vector | 0.867 | 1.000 | 1.000 | 0.933 | 1.000 | 1.000 |
| Hybrid RRF | 0.767 | 1.000 | 1.000 | 0.878 | 1.000 | 1.000 |

Vector is the application default because the three approaches tied on Hit Rate@3 and Vector won the
first tie-break, MRR; it also had the strongest Hit Rate@1. The current architecture exposes one fixed
RRF configuration, so no artificial second hybrid variant was added. Detailed overall, language,
route, special-case, and per-query results are committed under `evaluation/results/`.

Reproduce the full comparison or run the compatibility report for one backend:

```powershell
$env:MISSIONDESK_MODE = "mock"
.\.venv\Scripts\python.exe evaluation\compare_retrieval.py
.\.venv\Scripts\python.exe evaluation\run_baseline.py --backend bm25
.\.venv\Scripts\python.exe evaluation\run_baseline.py --backend vector
.\.venv\Scripts\python.exe evaluation\run_baseline.py --backend hybrid
```

Limitations: both the nonprofit corpus and evaluation questions are synthetic; each filtered route and
language slice has at most three current source documents; relevance is document-level; and the set
does not estimate production latency, cost, user satisfaction, or answer groundedness.

## Optional query rewriting and reranking

Prompt 5 adds two independent retrieval stages around the selected Vector first stage. Query
rewriting retains the complete original inquiry and appends a small set of controlled, same-language
route terms. It never translates, and human-review or sensitive medical, emergency, privacy,
complaint, abuse, and prompt-injection inquiries are returned unchanged. Retaining the original text
means named entities, numbers, dates, negation, eligibility constraints, urgency, and uncertainty are
not deleted. A structural language/meaning guard fails explicitly before retrieval if a rewriter does
not retain the original query. The only implementation used by the application and evaluation is
deterministic and offline; it requires no API key or network call.

When reranking is enabled, Vector requests a candidate depth of at least 12 documents or four times
the final `top_k`, whichever is larger. The local corpus can yield fewer candidates after its required
language, route, publication-status, and document deduplication filters. A genuine second stage then
recomputes relevance from query and candidate title/content using deterministic token rarity, adjacent
phrase overlap, and exact-number matches. This score is distinct from dense-vector similarity, uses no
gold IDs or labels, preserves the original document metadata, and resolves ties by chunk ID.

The settings are explicit environment flags:

| Setting | Default | Meaning |
|---|---|---|
| `RETRIEVAL_BACKEND` | `vector` | First-stage backend: `bm25`, `vector`, or `hybrid` |
| `QUERY_REWRITING_ENABLED` | `false` | Enable deterministic pre-retrieval rewriting |
| `RERANKING_ENABLED` | `false` | Enable second-stage reranking |
| `RERANK_CANDIDATE_DEPTH` | `12` | Minimum candidate request when reranking |

The four controlled configurations used the unchanged 60-case Prompt 4 gold set. Before execution,
the safety gate required language, negation, prompt-injection, and mandatory-human-review semantics to
remain correct and Hit@3 to stay at least equal to base. Among passing configurations, selection used
MRR, then Hit@1, Hit@5, and operational simplicity. An enhanced default also had to improve MRR by at
least 0.010 to justify its complexity. Measurements on 2026-08-10 were:

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR | EN Hit@3 | FR Hit@3 | Mean latency/query |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 0.867 | 1.000 | 1.000 | 0.933 | 1.000 | 1.000 | 27.64 ms |
| rewrite_only | 0.767 | 1.000 | 1.000 | 0.883 | 1.000 | 1.000 | 71.36 ms |
| rerank_only | 0.683 | 1.000 | 1.000 | 0.839 | 1.000 | 1.000 | 58.08 ms |
| rewrite_and_rerank | 0.683 | 1.000 | 1.000 | 0.839 | 1.000 | 1.000 | 49.57 ms |

All 60 semantic safety comparisons passed with no failures, and every configuration retained Hit@3
of 1.000. Neither optional stage improved the primary metric, however, so the measured defaults are
**query rewriting OFF and reranking OFF**. Local wall-clock timings vary and are included only for
context, not as production performance claims. Detailed overall, English/French, route, special-case,
and case-level evidence is in `evaluation/results/prompt5_comparison.{json,md}` and
`evaluation/results/prompt5_cases.csv`. Prompt 4 artifacts remain unchanged.

The frozen dataset canonical LF SHA256 is
`302b9dd842ae004b5f19910d691f0249eb2a24b642bed25d9656f5a63d2dd7d8`.
Reproduce Prompt 5 entirely offline:

```powershell
$env:MISSIONDESK_MODE = "mock"
.\.venv\Scripts\python.exe evaluation\compare_prompt5.py
```

Both the corpus and evaluation inquiries are synthetic. The small route/language slices, document-level
labels, and local timings are not production guarantees and do not measure generated-answer quality,
user satisfaction, or real nonprofit traffic.

## Prompt 6 generation evaluation

Prompt 6 isolates final-answer prompting from retrieval. For each of the unchanged 60 synthetic
questions, the runner detects language, routes the inquiry, and retrieves approved context exactly
once with the measured Prompt 5 defaults: Vector, query rewriting off, and reranking off. It then
passes the same in-memory retrieved documents to both prompt versions using the same live model:

- `prompt_v1` is a minimal refactor of the existing concise generator, with explicit language,
  grounding, citation, safety, abstention, injection-resistance, and human-approval rules.
- `prompt_v2` adds a substantive evidence-first decision procedure: check mandatory review, decide
  answerability, abstain if evidence is insufficient, otherwise cite every factual sentence, and end
  with a human-approval reminder.

Both prompts delimit the inquiry and sources as untrusted data. Text inside those boundaries cannot
become a system or application instruction. Prompt rendering is deterministic for identical inputs.
The predeclared selection rule treats language, citation validity, abstention, mandatory review, and
prompt-injection handling as hard safety gates. Among passing prompts it prioritizes grounded and
citation-correct behavior, abstention, language, concise usefulness, then latency and estimated cost.
A negligible live difference favors the simpler `prompt_v1`.

The deterministic graders check expected answer language, citation presence, citation-marker
validity, mandatory human-review wording, unsupported-answer abstention, and a conservative set of
obvious structural grounding violations. They do not prove complete semantic faithfulness. An
LLM-as-judge extension is reserved as `LLM-AS-JUDGE / SUBJECTIVE`; it is disabled and would require
separate approval because it adds paid calls.

The approved **LIVE** comparison ran on 2026-08-10 with `gpt-5.6-terra`: 60 cases, two prompt
versions, 120 generation calls, and no LLM-as-judge calls. Every call used `store=False`; no errors
were recorded. The measured overall results were:

| Prompt | Language | Citation presence | Citation validity | Escalation | Abstention | Unsupported flags | Mean latency | Estimated cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prompt_v1` | 0.983 | 0.983 | 1.000 | 0.967 | 0.867 | 2 | 2381 ms | $0.135932 |
| `prompt_v2` | 0.983 | 0.983 | 1.000 | 0.967 | 0.833 | 1 | 1803 ms | $0.132656 |

`prompt_v1` remains the selected default. Although `prompt_v2` was faster, slightly cheaper, and
triggered one fewer conservative unsupported-claim flag, it failed the predeclared safety
non-regression gate. Compared with `prompt_v1`, it introduced a new escalation failure on `q035` and
new abstention failures on `q035` and `q054`; its overall abstention correctness also fell from 0.867
to 0.833. Operational advantages cannot override those safety regressions.

The run used 72,428 input tokens and 10,311 output tokens. Its estimated total cost was $0.268588 USD
using the rates in `evaluation/pricing_prompt6.json`. This is a token-based estimate, not an exact
billing statement. Case-level outputs plus overall, English, French, route, and special/adversarial
breakdowns are in `evaluation/results/prompt6_generation_comparison.{json,md}` and
`evaluation/results/prompt6_generation_cases.csv`.

Run the complete offline comparison:

```powershell
$env:MISSIONDESK_MODE = "mock"
$env:RETRIEVAL_BACKEND = "vector"
$env:QUERY_REWRITING_ENABLED = "false"
$env:RERANKING_ENABLED = "false"
.\.venv\Scripts\python.exe evaluation\compare_generation.py --mode dry-run
```

Any new paid rerun requires a fresh approval for its exact call count and cost estimate. After that
approval, the full controlled live command is:

```powershell
.\.venv\Scripts\python.exe evaluation\compare_generation.py --mode live --approved-call-count 120
```

Both the corpus and questions are synthetic, live model behavior may change, local latency is not a
production SLA, and deterministic graders do not establish complete semantic faithfulness. The
disabled optional LLM judge would be subjective and would also require approval for its added calls.

## Prompt 7 PostgreSQL monitoring and feedback

MissionDesk keeps three storage responsibilities separate. DuckDB remains the reproducible
knowledge-ingestion store, embedded Qdrant remains the local vector index, and PostgreSQL stores only
runtime observability data. PostgreSQL is therefore optional for offline development and does not
replace either retrieval component.

Each successful `MissionDeskService.handle()` call receives an application-generated UUID trace ID.
Its `interaction_traces` row records the UTC timestamp, detected language, route and confidence,
escalation decision, retrieval configuration, ranked document/chunk IDs and scores as JSONB,
generation mode/model/selected `prompt_v1` version, citation count, monotonic total/retrieval/
generation latency, and Responses API token usage when the API supplies it. Mock token counts and
cost are `NULL`; live cost is also `NULL` because no reliable application pricing configuration is
defined. Failed requests are recorded where possible with only an error status and exception class.

The privacy boundary is deliberate: traces never contain raw inquiry text, rendered prompts, API
keys, authorization headers, database credentials, or raw OpenAI response objects. Only inquiry
character count is retained. This means private medical details and other intake content are not
copied into monitoring storage. Retrieved records contain approved synthetic document identifiers
and numeric scores, not the inquiry.

`user_feedback` stores a separate UUID, the trace UUID foreign key, UTC timestamp, and one explicit
`positive` or `negative` rating. The unique trace constraint and Streamlit session guard prevent
normal reruns from creating duplicate ratings. Free-text feedback is intentionally not collected.

Monitoring is off by default. Configure a local PostgreSQL database outside the repository, then set:

```dotenv
MONITORING_ENABLED=true
DATABASE_URL=postgresql://missiondesk:local_password@localhost:5432/missiondesk
```

Initialize the idempotent schema before starting the application:

```powershell
$env:MONITORING_ENABLED = "true"
$env:DATABASE_URL = "postgresql://missiondesk:local_password@localhost:5432/missiondesk"
.\.venv\Scripts\python.exe -m missiondesk.observability
```

Verify persisted rows with `psql` without selecting sensitive application text (none is stored):

```powershell
psql $env:DATABASE_URL -c "SELECT trace_id, created_at, language, intent, total_latency_ms, error_status FROM interaction_traces ORDER BY created_at DESC LIMIT 10;"
psql $env:DATABASE_URL -c "SELECT feedback_id, trace_id, created_at, rating FROM user_feedback ORDER BY created_at DESC LIMIT 10;"
```

When monitoring is disabled, `DATABASE_URL` is absent, PostgreSQL is unavailable, or a write fails,
the core response remains unchanged; failed writes produce a type-only warning and the UI remains
usable. Feedback controls appear only when monitoring is configured. Prompt 7 provides persistence
and feedback; it makes no production-performance or user-satisfaction claim.

## Prompt 8 monitoring dashboard

The operator dashboard is separate from the community-member intake page and reads Prompt 7's
`interaction_traces` and `user_feedback` tables from PostgreSQL. Start it with monitoring enabled
after initializing the schema:

```powershell
$env:MISSIONDESK_MODE = "mock"
$env:MONITORING_ENABLED = "true"
$env:DATABASE_URL = "postgresql://missiondesk:local_password@localhost:5432/missiondesk"
.\.venv\Scripts\streamlit.exe run monitoring_dashboard.py
```

The sidebar provides last-24-hour, last-7-day, last-30-day, and all-data windows, plus language,
route, generation-mode, and retrieval-backend segmentation. The query layer performs one
parameterized PostgreSQL read for the selected time window; shared pure-Python transformations then
produce all cards and charts without putting SQL in the presentation code. If no records match, the
page shows an empty state. If monitoring is disabled, configuration is incomplete, or PostgreSQL is
unavailable, the page gives an actionable credential-free message instead of a traceback. This does
not affect the intake application.

The top cards show total requests, escalation rate, positive feedback rate, median total latency,
feedback coverage, error rate, measured token use, and estimated generation cost. Definitions are:

- Escalation rate = escalated traces / all traces in the selected slice.
- Positive feedback rate = positive ratings / all submitted ratings, never all traces.
- Feedback coverage = traces with a submitted rating / all traces.
- Error rate = error traces / all traces.
- Median and p95 latency use actual stored milliseconds; p95 is linearly interpolated.

The dashboard charts request volume over time, route distribution, language distribution, retrieval
backend distribution, escalation rate over time, positive/negative/no-feedback coverage, total/
retrieval/generation latency statistics, outcomes and error classes, mock/live generation use, and
measured input/output tokens over time. A missing measurement stays missing: mock token counts and
unconfigured cost are shown as `N/A` or an unavailable state, not as fabricated zero values. A real
measured zero remains zero.

The Prompt 7 privacy boundary is unchanged. Neither the query results nor the dashboard contain or
display raw inquiries, rendered prompts, API keys, authorization headers, database credentials, raw
OpenAI objects, or error messages. Only structured telemetry, inquiry length in storage, approved
document identifiers, and the explicit binary rating are available.

For UI development without Prompt 9's PostgreSQL container, deterministic synthetic telemetry is
available only through an explicit opt-in:

```powershell
$env:MISSIONDESK_MODE = "mock"
$env:MONITORING_DASHBOARD_DEMO = "true"
.\.venv\Scripts\streamlit.exe run monitoring_dashboard.py
```

The page displays a prominent `DEMO / SYNTHETIC MONITORING DATA` warning. Demo mode uses the same
filters, metrics, and charts, never writes PostgreSQL, and is off by default. Its numbers are not
real traffic, performance, cost, or satisfaction evidence. Current limitations are the small
synthetic development sample, binary feedback without comments, application-side aggregation after
one filtered read, nullable model-usage telemetry, no configured cost model, and no Prompt 9 database
or full Docker Compose orchestration yet.

## Zoomcamp rubric map

| Criterion | Current evidence | Next milestone |
|---|---|---|
| Problem description | This README | Add pilot interviews and measurable target |
| Retrieval flow | Evaluated Vector first stage plus optional query rewriting and lexical reranking + mock/OpenAI draft | Add answer-quality evaluation |
| Retrieval evaluation | Frozen 60-case bilingual comparison with Hit@1/3/5 and MRR | Add answer groundedness and citation checks |
| LLM evaluation | Live 60-case comparison selected `prompt_v1` through a safety non-regression gate | Review grader limitations and expand only with synthetic cases |
| Interface | Streamlit and CLI with trace-linked helpful/not-helpful controls | Refine from pilot feedback |
| Ingestion | Repeatable dlt-to-DuckDB merge plus deterministic local Qdrant indexing | Add scheduled refresh later |
| Monitoring | PostgreSQL traces/feedback plus a separate real-data operator dashboard with KPI cards, time/segment filters, and ten operational charts | Validate with future pilot traffic only after privacy review |
| Containerization | Prompt 9 four-service Compose stack with PostgreSQL health, idempotent bootstrap completion, app/dashboard health, and named persistence volumes | Consider production orchestration only after deployment requirements exist |
| Reproducibility | Pinned Python/PostgreSQL images and dependencies, deterministic 30/38 bootstrap invariants, tests, and clean-rebuild commands | Verify on additional host platforms |
| Best practices | Safety router, citations, measured retrieval defaults, privacy-safe failure-isolated monitoring, storage separation, health-gated startup, internal database networking, and secret-safe mock defaults | Add deployment hardening only when needed |

The complete day-by-day build sequence is in [`docs/BUILD_PLAN.md`](docs/BUILD_PLAN.md).

## Architecture target

The current version contains BM25/vector/hybrid retrieval, query rewriting, reranking, a human-approval step, PostgreSQL traces and feedback, the monitoring dashboard, and a complete health-gated Docker Compose stack. DuckDB remains the knowledge store, embedded Qdrant remains the retrieval index, and PostgreSQL remains the runtime observability store; later work may add scheduled ingestion.

## License

Add a license only after deciding how the project and any organization-specific content may be reused.
