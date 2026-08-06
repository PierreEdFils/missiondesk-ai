# MissionDesk AI

MissionDesk AI is a bilingual intake and service-routing copilot for Canadian nonprofits and community organizations. It turns English or French inquiries into a classified route, retrieves approved information, drafts a cited response, and escalates sensitive or uncertain cases to a person.

This is an original capstone for the [DataTalksClub LLM Zoomcamp](https://github.com/DataTalksClub/llm-zoomcamp). The repository contains a deterministic routing and BM25 retrieval baseline, a publishable synthetic bilingual corpus with reproducible chunking, offline mock generation, OpenAI Responses API integration, Streamlit UI, evaluation seed set, tests, and Docker configuration.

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
3. Retrieve approved same-language content with BM25.
4. Draft a cited answer with OpenAI, or use deterministic mock mode without a key.
5. Flag the answer for normal approval or mandatory human review.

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

## Docker

```bash
cp .env.example .env.local
docker compose up --build
```

The app still works in mock mode while the API key remains a placeholder.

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

## Evaluation

`evaluation/gold_questions.jsonl` starts with English, French, sensitive, ambiguous, and prompt-injection cases. `evaluation/run_baseline.py` reports:

- Language accuracy
- Intent accuracy
- Retrieval Hit Rate@k
- Escalation accuracy

The final capstone will compare BM25, vector, and hybrid retrieval, then add MRR, LLM-as-judge groundedness, citation checks, query rewriting, reranking, latency, and cost.

## Zoomcamp rubric map

| Criterion | Current evidence | Next milestone |
|---|---|---|
| Problem description | This README | Add pilot interviews and measurable target |
| Retrieval flow | BM25 knowledge base + mock/OpenAI draft | Add vector and hybrid search |
| Retrieval evaluation | Seed gold set + Hit Rate | Compare three approaches and add MRR |
| LLM evaluation | Not complete | Compare two prompt/model configurations |
| Interface | Streamlit and CLI | Add feedback controls |
| Ingestion | Static JSON seed | Automate with dlt or Kestra |
| Monitoring | Not complete | PostgreSQL traces, feedback, five-plus charts |
| Containerization | App Dockerfile and Compose | Add database, ingestion, and dashboard services |
| Reproducibility | Pinned dependencies, tests, setup commands | Verify from a clean clone |
| Best practices | Safety router and citations | Hybrid search, query rewriting, reranking |

The complete day-by-day build sequence is in [`docs/BUILD_PLAN.md`](docs/BUILD_PLAN.md).

## Architecture target

The final version will contain scheduled ingestion, BM25/vector/hybrid retrieval, query rewriting, reranking, a human-approval step, PostgreSQL traces and feedback, a monitoring dashboard, and full Docker Compose startup.

## License

Add a license only after deciding how the project and any organization-specific content may be reused.
