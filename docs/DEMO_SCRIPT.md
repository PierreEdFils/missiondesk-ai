# 2–3 minute demo script

Record from a clean mock-mode Docker Compose run. Use only the synthetic examples below. Keep the
README, application, dashboard, and evaluation report open in separate tabs before recording.

## 0:00–0:20 — Problem

**Visible:** README title, problem statement, and five routes.

**Say:** “Community organizations receive English and French questions across services, events,
volunteering, donations, and sensitive cases. Staff need fast, consistent routing, but an AI system
must not invent policy or make unsupported decisions. MissionDesk finds approved information,
drafts a cited response, and keeps a person in control.”

## 0:20–0:45 — Architecture and repository

**Visible:** README Mermaid diagram, then briefly the `data`, `evaluation`, and `docker-compose.yml`
entries in the repository map.

**Say:** “The public knowledge base is fully synthetic and bilingual: 30 documents become 38
deterministic chunks through dlt and DuckDB. MissionDesk supports BM25, local Vector retrieval, and
Hybrid RRF. Docker Compose starts PostgreSQL, an idempotent bootstrap, the intake app, and a separate
monitoring dashboard. The default is offline mock generation.”

## 0:45–1:10 — English grounded inquiry

**Visible:** MissionDesk at `http://localhost:8501`. Select **English — volunteering**, submit, and
frame the Language, Route, Draft response, and Approved sources.

**Say:** “For ‘I would like to volunteer. How do I apply?’, the router detects English and the
volunteering route. The selected retriever finds current approved material, the draft stays grounded
in it, and the source is shown as a citation. The green state says it is ready for human approval—not
automatically sent.”

## 1:10–1:35 — French grounded inquiry

**Visible:** Select **Français — événement**, submit, and keep the French answer and citation visible.

**Say:** “The French inquiry, ‘Comment puis-je m’inscrire au prochain atelier?’, remains in French,
routes to events and registration, and produces a cited French draft from the French corpus. English
and French are measured separately in the evaluation.”

## 1:35–1:55 — Sensitive escalation

**Visible:** Select **Français — demande sensible**, submit, and frame the Human review warning and
the abstaining/handoff response.

**Say:** “A synthetic medical request activates the safety route. MissionDesk does not diagnose or
resolve it. It explains the handoff and requires human review. Complaints, emergencies, privacy
requests, prompt injection, ambiguity, and unsupported questions use the same human-control
boundary.”

## 1:55–2:15 — Feedback and monitoring

**Visible:** Return to one response, click **Helpful** or **Not helpful**, show confirmation, then open
`http://localhost:8502`. Frame KPI cards and the traffic, safety, and performance sections.

**Say:** “A user can submit one explicit rating per trace. PostgreSQL links feedback to privacy-safe
telemetry without storing the raw inquiry, prompt, credentials, or model response. The dashboard
filters local traces and shows request volume, routes, language, escalation, feedback, latency,
errors, generation mode, and measured token use.”

## 2:15–2:40 — Evaluation evidence

**Visible:** [docs/EVALUATION.md](EVALUATION.md), first the retrieval table, then the generation table.

**Say:** “The frozen benchmark has 60 cases—30 English, 30 French, including 22 special or
adversarial cases. BM25, Vector, and Hybrid all reached one-point-zero Hit Rate at three. Vector was
selected because its MRR, zero-point-nine-three-three, won the tie-break. Rewriting and reranking
were evaluated but reduced MRR, so they stay off. Two live prompt versions were also compared;
prompt one remains selected because prompt two introduced safety regressions.”

## 2:40–3:00 — Reproducibility and close

**Visible:** `docker compose ps` with healthy services, then [docs/SETUP.md](SETUP.md) test/health
commands and the repository home.

**Say:** “A reviewer can reproduce the complete local stack with Docker Compose, verify Streamlit
health endpoints, run the test suite, and rerun retrieval evaluation in mock mode. MissionDesk is a
bilingual, evaluated, observable, human-supervised RAG prototype—not a production CRM or autonomous
decision-maker.”

## Screenshot status and remaining manual captures

Five real mock-mode captures are committed under `docs/images/`: home, English grounded response,
French grounded response, sensitive human review, and the dashboard's clearly labelled deterministic
demo mode. Crop out browser profiles, local usernames, secrets, connection strings, and unrelated
tabs in any replacement capture.

1. **Home/interface:** `http://localhost:8501` before submission; include title, bilingual caption,
   example selector, text area, submit button, and sidebar prototype settings.
2. **English grounded response:** submit the volunteering example; include English language, correct
   route, draft, at least one Approved source citation, and approval state.
3. **French grounded response:** submit the French event example; include French language, route,
   French draft, citation, and approval state.
4. **Sensitive/human review:** submit the French sensitive example; include Human review warning and
   the non-diagnostic handoff text.
The following four captures remain manual because they require the real PostgreSQL-backed Compose
stack or a prepared terminal view:

1. **Feedback controls:** on a monitored response, include both rating buttons; optionally capture a
   second frame after one click showing the saved confirmation and disabled controls.
2. **PostgreSQL-backed monitoring overview:** `http://localhost:8502` after several synthetic local
   interactions; include filters, KPI cards, and at least traffic/routing plus safety/quality charts.
   This should replace or supplement the committed clearly labelled demo-mode dashboard capture.
3. **Evaluation results:** render [docs/EVALUATION.md](EVALUATION.md) or the committed result reports;
   include both retrieval selection and generation selection tables with headings.
4. **Healthy stack:** capture `docker compose ps`; include all four service names, healthy app and
   dashboard, healthy PostgreSQL, and bootstrap exited with code 0. Do not show environment values.

Store approved replacement captures under `docs/images/` and add links only after verifying every
image renders.
