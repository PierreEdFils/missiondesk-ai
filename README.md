# MissionDesk AI

MissionDesk AI is a bilingual English/French intake and service-routing copilot for Canadian
nonprofits and community organizations. It helps staff turn a community member's question into a
consistent route, find approved information, and prepare a cited draft while preserving human
control. The public corpus and all demonstration traffic are synthetic.

This is an LLM Zoomcamp capstone prototype, not a production nonprofit CRM, emergency service,
medical adviser, eligibility decision-maker, or autonomous case-management system.

## Problem and user workflow

Small organizations receive inquiries across languages and service areas. Staff must identify the
request, find current information, draft a response, and recognize cases that require a person.
MissionDesk supports five routes:

1. Services and eligibility
2. Events and registration
3. Volunteering
4. Membership and donations
5. Human review for sensitive, unclear, complaint-related, unsupported, or unsafe inquiries

The completed application flow is:

```text
User inquiry
-> language / safety / intent routing
-> retrieval
-> optional query rewriting
-> optional reranking
-> grounded generation
-> citations
-> human-review decision
-> explicit user feedback
-> privacy-safe PostgreSQL trace
-> monitoring dashboard
```

The default Compose configuration is deterministic mock generation with Vector retrieval. Query
rewriting and reranking are implemented and evaluated experiments, but remain off because they did
not beat the base configuration. Live OpenAI Responses API generation is optional and never needed
for tests or normal review.

## Architecture

```mermaid
flowchart LR
    U["User (EN/FR)"] --> APP["MissionDesk Streamlit app"]
    APP --> ROUTER["Language / intent / safety router"]
    ROUTER --> RET["Retrieval layer"]
    RET --> BM25["BM25"]
    RET --> VEC["Vector / embedded Qdrant"]
    RET --> HYB["Hybrid RRF"]
    RET --> GEN["Mock or OpenAI grounded generation"]
    GEN --> REVIEW["Human review / approval"]
    REVIEW --> U
    APP --> OBS["Privacy-safe trace + feedback"]
    OBS --> PG[(PostgreSQL)]
    PG --> DASH["Monitoring dashboard"]
    RAW["Synthetic bilingual JSON"] --> INGEST["dlt ingestion"]
    INGEST --> DUCK[(DuckDB)]
    DUCK --> RET
    BOOT["Compose bootstrap"] --> INGEST
    BOOT --> VEC
    BOOT --> PG
```

DuckDB stores the ingested knowledge corpus, embedded Qdrant stores the local dense-vector index,
and PostgreSQL stores runtime observability data. These roles are intentionally separate.

## Data and ingestion

The committed corpus contains exactly **30 fictional source documents**: 15 English and 15 French,
with six documents per route. Fixed 100-word windows with 20-word overlap produce **38 deterministic
chunks**. Records include language, route, title, fictional `example.org` source URL, source type,
effective/update dates, checksums, bilingual pair IDs, and publication status. Retrieval accepts
only `current` records.

[`data/raw/source_documents.json`](data/raw/source_documents.json) is the source artifact and
[`data/processed/knowledge_chunks.json`](data/processed/knowledge_chunks.json) is the reproducible
chunk artifact. dlt validates and merge-loads both resources into DuckDB; stable primary keys make
unchanged runs idempotent. See [the data documentation](data/README.md) for schema, counts,
chunking, checksums, and privacy limitations.

## Retrieval and measured selection

MissionDesk implements:

- **BM25** lexical matching, with no embedding model or vector index.
- **Vector retrieval** using local FastEmbed inference and embedded Qdrant.
- **Hybrid RRF**, combining BM25 and Vector ranks with Reciprocal Rank Fusion (`k=60`).
- **Query rewriting**, a conservative offline same-language expansion that retains the full query
  and leaves sensitive/human-review inquiries unchanged.
- **Reranking**, a deterministic second stage using token rarity, phrase overlap, and exact-number
  signals over a deeper candidate request.

The frozen benchmark has **60 synthetic cases**: 30 English, 30 French, 12 per route, and 22 tagged
special/adversarial cases. Hit Rate@k measures whether an expected source appears in the first `k`
documents; MRR rewards placing the first relevant source earlier.

| Backend | Hit@1 | Hit@3 | Hit@5 | MRR | EN Hit@3 | FR Hit@3 | Special Hit@3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.800 | 1.000 | 1.000 | 0.897 | 1.000 | 1.000 | 1.000 |
| **Vector** | **0.867** | **1.000** | **1.000** | **0.933** | **1.000** | **1.000** | **1.000** |
| Hybrid RRF | 0.767 | 1.000 | 1.000 | 0.878 | 1.000 | 1.000 | 1.000 |

All backends tied on the primary Hit@3 metric. Vector became the default because it won the first
predeclared tie-break, MRR, and also had the best Hit@1. Hybrid was implemented and evaluated but
was not superior on this small corpus.

The follow-up experiment kept Vector fixed:

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---:|---:|---:|---:|
| **Base** | **0.867** | **1.000** | **1.000** | **0.933** |
| Rewrite only | 0.767 | 1.000 | 1.000 | 0.883 |
| Rerank only | 0.683 | 1.000 | 1.000 | 0.839 |
| Rewrite + rerank | 0.683 | 1.000 | 1.000 | 0.839 |

All 60 safety-regression checks passed, but no enhancement improved ranking. The selected default is
therefore **Vector, rewriting off, reranking off**. Full methods, commands, artifacts, latency
context, and limitations are in [docs/EVALUATION.md](docs/EVALUATION.md).

## Generation evaluation

The committed live evaluation compared `prompt_v1` and `prompt_v2` with `gpt-5.6-terra` over the
same 60 cases and identical retrieved context. No new paid evaluation is required to review it.

| Prompt | Language correct | Citation present | Citation valid | Escalation correct | Abstention correct | Unsupported failures | Mean latency | Estimated cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **prompt_v1** | 0.983 | 0.983 | 1.000 | 0.967 | **0.867** | 2 | 2381.16 ms | $0.135932 |
| prompt_v2 | 0.983 | 0.983 | 1.000 | 0.967 | 0.833 | 1 | 1803.09 ms | $0.132656 |

`prompt_v1` remains selected because `prompt_v2` introduced three case-level safety regressions
(`q035` escalation and abstention; `q054` abstention). The graders are deterministic conservative
heuristics, not an LLM-as-judge, and do not prove semantic faithfulness. Latency is local
wall-clock context, not an SLA; cost is an estimate from the committed pricing snapshot.

## Safety, citations, and human oversight

The deterministic router sends medical, emergency, privacy, complaint, abuse, payment-dispute,
prompt-injection, ambiguous, and unsupported requests to human review. Generation treats inquiries
and retrieved content as untrusted data, uses only supplied approved sources for factual claims,
and must not invent citation markers. If evidence is insufficient, the system abstains and
recommends follow-up.

Every response is a draft. A person must approve it before it is sent or used for any consequential
or external action. MissionDesk assists retrieval, routing, and drafting; it does not independently
make high-stakes decisions.

## Feedback, monitoring, and privacy

When monitoring is enabled, each answer receives a UUID trace. PostgreSQL stores structured routing,
retrieval configuration, approved document/chunk identifiers and scores, generation metadata,
citations count, latency, token/cost telemetry when available, inquiry **character count**, and
success/error class. It does **not** store raw inquiry text, rendered prompts, API keys, credentials,
error messages, or raw model responses.

The UI accepts one helpful/not-helpful rating per trace. A session guard prevents repeat clicks and
a PostgreSQL uniqueness constraint makes duplicate writes safe. Trace-write failures do not block
answer generation.

The separate dashboard reads PostgreSQL and provides eight KPI cards plus ten views: request volume,
route, language, backend, escalation rate, feedback/coverage, component latency, outcomes/errors,
generation mode, and token usage. Filters cover time window, language, route, generation mode, and
retrieval backend. It shows explicit disabled, empty, or unavailable states and never claims that
local synthetic traffic is production traffic. See [docs/MONITORING.md](docs/MONITORING.md).

## Real interface captures

These images were captured from the running repository in mock mode; the dashboard image is visibly
labelled as deterministic synthetic demo data.

| MissionDesk home | English grounded response |
|---|---|
| ![MissionDesk home interface](docs/images/missiondesk-home.png) | ![English volunteering response from MissionDesk](docs/images/missiondesk-english-grounded.png) |

| French grounded response | Sensitive human-review result |
|---|---|
| ![French event response from MissionDesk](docs/images/missiondesk-french-grounded.png) | ![French sensitive inquiry routed to human review](docs/images/missiondesk-human-review.png) |

![MissionDesk monitoring dashboard using clearly labelled synthetic demo records](docs/images/monitoring-dashboard-synthetic-demo.png)

## Run the complete local stack

Docker Compose is the recommended reviewer path:

```powershell
git clone https://github.com/PierreEdFils/missiondesk-ai.git
Set-Location missiondesk-ai
docker compose up --build -d
docker compose ps
```

Open the application at <http://localhost:8501> and monitoring at
<http://localhost:8502>. The first bootstrap may take several minutes while it downloads the pinned
public multilingual FastEmbed model (about 0.22 GB). The four services are `postgres`, `bootstrap`,
`app`, and `dashboard`; app and dashboard wait for healthy PostgreSQL and successful bootstrap.

`postgres-data` persists traces/feedback. `missiondesk-runtime` persists DuckDB, embedded Qdrant,
dlt state, and the model cache. Compose defaults to mock generation, Vector retrieval, and monitoring
enabled. Stop safely without deleting data:

```powershell
docker compose down
```

A clean rebuild with `docker compose down -v` permanently deletes both named volumes. Use it only
when that loss is intended. This is a local demonstration architecture, not a production deployment:
it has development credentials, one database instance, and no TLS, backups, external secret manager,
or production orchestration. Exact native and Docker instructions are in
[docs/SETUP.md](docs/SETUP.md).

## Repository map

```text
missiondesk-ai/
├── src/missiondesk/       # routing, retrieval, generation, ingestion, observability
├── data/                  # synthetic source and deterministic chunk artifacts
├── evaluation/            # gold set, runners, and committed result artifacts
├── tests/                 # unit, integration, evaluation, monitoring, and Docker tests
├── docs/                  # setup, evaluation, monitoring, demo, and build plan
├── streamlit_app.py       # community-member interface
├── monitoring_dashboard.py
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── README.md
```

## Reviewer evidence map

This map follows the current official [LLM Zoomcamp project rubric](https://github.com/DataTalksClub/llm-zoomcamp/blob/main/project.md).
It points to evidence rather than self-awarding points.

| Rubric item | Concrete evidence |
|---|---|
| Problem description | README problem, audience, five routes, prototype boundary, and user flow |
| Retrieval flow | `src/missiondesk/service.py`, `retrieval_pipeline.py`, `llm.py`, Streamlit UI |
| Retrieval evaluation | [docs/EVALUATION.md](docs/EVALUATION.md), `compare_retrieval.py`, committed JSON/CSV/Markdown results |
| LLM evaluation | [docs/EVALUATION.md](docs/EVALUATION.md), `compare_generation.py`, committed live comparison and selection file |
| Interface | `streamlit_app.py`, bilingual examples, citations, escalation and feedback controls |
| Ingestion pipeline | `src/missiondesk/ingestion.py`, dlt/DuckDB, deterministic 30/38 bootstrap checks |
| Monitoring | [docs/MONITORING.md](docs/MONITORING.md), PostgreSQL feedback plus ten dashboard views |
| Containerization | `docker-compose.yml`: database, bootstrap, app, dashboard, health/dependency gates, volumes |
| Reproducibility | [docs/SETUP.md](docs/SETUP.md), pinned dependencies/images, committed corpus, tests and health checks |
| Hybrid search | `hybrid_retrieval.py` and measured RRF row in retrieval comparison |
| Document reranking | `reranking.py`, controlled experiment artifacts; evaluated but disabled by default |
| Query rewriting | `rewriting.py`, safety guards and controlled experiment; evaluated but disabled by default |
| Extra evidence | Human-control boundary, bilingual safety cases, privacy-minimized traces, feedback idempotency |
| Cloud deployment bonus | Not claimed; this milestone intentionally remains local |

## Documentation

- [Reviewer setup and reproducibility](docs/SETUP.md)
- [Retrieval and generation evaluation](docs/EVALUATION.md)
- [Monitoring, feedback, and privacy](docs/MONITORING.md)
- [2–3 minute demo script and manual screenshot checklist](docs/DEMO_SCRIPT.md)
- [Historical build plan](docs/BUILD_PLAN.md)

## Limitations

- Corpus, questions, and demonstration traffic are small and synthetic.
- Deterministic routing and grading can miss paraphrases or nuanced meaning.
- Document-level relevance on small route/language slices overstates generalization.
- Embedded local storage and development credentials are not a production topology.
- Live generation depends on an external paid API and was not rerun for this documentation milestone.
- No cloud deployment is included.

## License

No license has been selected. A reuse license remains a project-owner decision.
