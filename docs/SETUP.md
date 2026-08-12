# Reviewer setup and reproducibility

Docker Compose is the recommended clean-review path. Native Python mode is useful for individual
tests and evaluation. All routine commands below use deterministic mock generation and make no paid
OpenAI calls.

## Requirements

- Git
- Docker Desktop with Compose v2 for the full stack
- Python 3.12 for native development
- Windows PowerShell

## Clean clone and Docker Compose

```powershell
git clone https://github.com/PierreEdFils/missiondesk-ai.git
Set-Location missiondesk-ai
docker compose config
docker compose build
docker compose up -d
docker compose ps
```

The first run downloads the public FastEmbed model (about 0.22 GB) during `bootstrap` and can take
several minutes. Watch progress and service logs with:

```powershell
docker compose logs bootstrap
docker compose logs app
docker compose logs dashboard
```

The expected steady state is:

- `postgres`: running and healthy
- `bootstrap`: exited successfully with code 0
- `app`: running and healthy
- `dashboard`: running and healthy

Check the same Streamlit endpoints used by Compose:

```powershell
(Invoke-WebRequest -UseBasicParsing http://localhost:8501/_stcore/health).Content
(Invoke-WebRequest -UseBasicParsing http://localhost:8502/_stcore/health).Content
```

Open:

- MissionDesk: <http://localhost:8501>
- Monitoring dashboard: <http://localhost:8502>

Compose uses mock generation, Vector retrieval, rewriting/reranking off, and PostgreSQL monitoring
on. The bootstrap idempotently creates the 30-document/38-chunk DuckDB corpus, a 38-point embedded
Qdrant index, and the PostgreSQL schema. No manual knowledge-base copy is required.

Stop containers while preserving both named volumes:

```powershell
docker compose down
```

To build again after source changes:

```powershell
docker compose build
docker compose up -d
```

`docker compose down -v` is a destructive clean rebuild: it permanently deletes PostgreSQL traces
and feedback plus generated DuckDB, Qdrant, dlt state, and the model cache. Do not use `-v` unless
that data loss is intended.

## Native Python setup

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
& .\.venv\Scripts\Activate.ps1
python -m pip install -e .
Copy-Item .env.example .env.local
```

Keep `.env.local` untracked. For guaranteed offline operation, edit it to set:

```dotenv
MISSIONDESK_MODE=mock
MONITORING_ENABLED=false
```

Do not put secrets in `.env.example`, documentation, screenshots, commits, or issue text.

Create the local knowledge stores and run the app:

```powershell
python -m missiondesk.ingestion
python -m missiondesk.vector_index
$env:MISSIONDESK_MODE = "mock"
streamlit run streamlit_app.py
```

The initial vector-index command downloads the same public multilingual model. For an entirely
dependency-light run that does not initialize FastEmbed or Qdrant:

```powershell
$env:MISSIONDESK_MODE = "mock"
$env:RETRIEVAL_BACKEND = "bm25"
streamlit run streamlit_app.py
```

Run the monitoring dashboard natively only when PostgreSQL is available and the schema has been
initialized:

```powershell
$env:MONITORING_ENABLED = "true"
$env:DATABASE_URL = "postgresql://missiondesk:local_password@localhost:5432/missiondesk"
python -m missiondesk.observability
streamlit run monitoring_dashboard.py --server.port 8502
```

The connection string above is an example only; use your own local values. For an explicitly
synthetic dashboard preview without PostgreSQL:

```powershell
$env:MONITORING_ENABLED = "false"
$env:MONITORING_DASHBOARD_DEMO = "true"
streamlit run monitoring_dashboard.py --server.port 8502
```

## Tests and offline evaluation

```powershell
$env:MISSIONDESK_MODE = "mock"
python -m unittest discover -s tests -v
python evaluation\run_baseline.py
python evaluation\compare_retrieval.py
python evaluation\compare_prompt5.py
```

Vector comparisons require the local DuckDB/Qdrant index and cached model prepared above. The
generation comparison defaults to a free deterministic dry run:

```powershell
python evaluation\compare_generation.py --mode dry-run
```

Do not add `--mode live` during routine verification. Live comparison requires a usable key and an
explicit approved call count of 120.

## Optional live generation

Live mode is opt-in and may incur API charges. Put a usable key only in untracked `.env.local`, set
`MISSIONDESK_MODE=live`, and select the desired model. The adapter uses the OpenAI Responses API
with `store=False`. The checked-in Compose stack deliberately does not inject a key; use an external
secret mechanism and a local override if live Docker testing is explicitly authorized.

## Configuration reference

The authoritative template is [`.env.example`](../.env.example). Important defaults are Vector
retrieval, `TOP_K=3`, query rewriting off, reranking off, and monitoring off in native mode. Compose
overrides monitoring on and generation to mock. Host ports may be changed with `MISSIONDESK_PORT`
and `MONITORING_DASHBOARD_PORT`.

## Troubleshooting

- If app/dashboard wait, inspect `docker compose logs bootstrap`; the first model download is slow.
- A missing/incompatible Vector collection fails with an indexing instruction instead of silently
  falling back.
- The dashboard displays a credential-free unavailable message if PostgreSQL cannot be reached;
  the intake application remains independent.
- PostgreSQL is internal-only in Compose and intentionally has no host port.
