# MissionDesk AI contributor guidance

MissionDesk AI is a bilingual English/French intake and service-routing copilot for Canadian nonprofits. Preserve the working deterministic offline baseline: language detection, five-route classification, BM25 retrieval, mock generation, optional OpenAI Responses API generation, Streamlit, evaluation, tests, and Docker support.

## Repository map

- `src/missiondesk/`: application logic, routing, retrieval, configuration, and generation adapters
- `streamlit_app.py`: Streamlit user interface
- `tests/`: unit and service tests
- `evaluation/`: gold seed data and baseline evaluation runner
- `data/`: synthetic, approved-for-demo knowledge base
- `docs/`: build plan and project documentation

## Local setup and verification (PowerShell)

Use Python 3.12 and a repository-local virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Run the offline checks from the repository root:

```powershell
$env:MISSIONDESK_MODE = "mock"
python -m unittest discover -s tests -v
python evaluation\run_baseline.py
streamlit run streamlit_app.py
```

Mock mode is required for routine development, tests, evaluation, and health checks. Do not make paid API calls unless the task explicitly requires live-mode verification.

## Safety and completion rules

Never commit `.env.local`, Streamlit secrets, API keys, real intake submissions, personal information, health details, or unapproved internal documents. Keep demo and test data synthetic. Do not print or search for secret values.

Changes must preserve English and French behavior, the five supported routes, human escalation rules, grounded citations, and deterministic offline operation. Add or update focused tests when behavior changes. A milestone is not done until unit tests, baseline evaluation, relevant startup checks, and repository diff/secret hygiene verification all pass.
