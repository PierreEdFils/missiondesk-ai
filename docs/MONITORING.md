# Monitoring, feedback, and privacy

MissionDesk monitoring is a local capstone observability layer, not production monitoring. The
Streamlit intake app writes privacy-minimized traces and explicit feedback to PostgreSQL; the
separate Streamlit dashboard reads those tables.

## Trace and feedback model

`interaction_traces` uses a UUID `trace_id` and stores:

- timestamp, detected language, route, routing confidence, and escalation flag/reason;
- retrieval backend, rewriting/reranking flags, top-k, and approved document/chunk IDs, ranks, and
  scores;
- generation mode/model/prompt version and citation count;
- total/retrieval/generation latency;
- token counts and estimated generation cost when available;
- inquiry character count; and
- success/error state plus exception class.

`user_feedback` stores a UUID, trace ID foreign key, timestamp, and `positive` or `negative` rating.
There is one rating per trace. The UI prevents a second submission in the same session; PostgreSQL's
unique constraint and `ON CONFLICT DO NOTHING` make duplicate requests idempotent across sessions.

Trace persistence is failure-isolated: a database error is logged by exception class and does not
change the generated answer. Feedback failure is visible to the UI but does not remove the answer.

## Privacy boundary

PostgreSQL does not store raw inquiry text, rendered system/user prompts, API keys, database
credentials, raw model responses, or exception messages. It stores inquiry length and structured
approved-source identifiers, which still require normal access control in any real deployment. The
dashboard joins traces to feedback without exposing raw content.

The committed demo corpus and optional dashboard demo records are synthetic. Compose dashboard demo
mode is off, so its charts reflect only local records created through that stack. Neither source is
production traffic.

## Dashboard

[`monitoring_dashboard.py`](../monitoring_dashboard.py) reads PostgreSQL with a 30-second cache. Its
filters are:

- time window: 24 hours, 7 days, 30 days, or all data;
- language;
- route;
- generation mode; and
- retrieval backend.

Eight KPI cards show total requests, escalation rate, positive-feedback rate, median total latency,
feedback coverage, error rate, measured tokens, and estimated generation cost. Positive rate uses
submitted ratings only; missing telemetry is `N/A`.

The ten implemented visualizations are:

1. Request volume over time
2. Route distribution
3. Language distribution
4. Retrieval backend distribution
5. Escalation rate over time
6. Explicit feedback and coverage
7. Latency by component (mean, median, p95)
8. Request outcomes and errors
9. Generation mode usage
10. Measured input/output token usage over time

The dashboard stops with clear messages when monitoring is disabled, the URL is absent, PostgreSQL
is unavailable, no rows match, or token telemetry is absent. Connection details are never included
in the unavailable message, and the intake app remains independently available.

## Run with Docker Compose

```powershell
docker compose up --build -d
docker compose ps
```

Open <http://localhost:8501>, submit a synthetic inquiry, and use Helpful or Not helpful beneath the
answer. Then open <http://localhost:8502>; cached data refreshes within 30 seconds.

Inspect privacy-safe rows without publishing raw content:

```powershell
docker compose exec postgres psql -U missiondesk -d missiondesk -c "SELECT trace_id, language, intent, generation_mode, inquiry_char_count, error_status FROM interaction_traces ORDER BY created_at DESC LIMIT 10;"
docker compose exec postgres psql -U missiondesk -d missiondesk -c "SELECT feedback_id, trace_id, rating FROM user_feedback ORDER BY created_at DESC LIMIT 10;"
```

Stop while preserving `postgres-data`:

```powershell
docker compose down
```

See [docs/SETUP.md](SETUP.md) for native configuration and health checks.

## Limitations

- Local PostgreSQL has no production access-control, retention, migration, backup, or HA design.
- Trace metadata can still be sensitive operational information.
- Mock mode has no token/cost measurements, so those cards and charts may be unavailable.
- User feedback is sparse and self-selected; it is not a groundedness score.
- The dashboard aggregates the selected rows in process and is intended for demonstration scale.
- No alerting, distributed tracing, or production SLO is implemented.
