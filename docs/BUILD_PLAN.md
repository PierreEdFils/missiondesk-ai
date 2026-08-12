# MissionDesk AI historical build plan

This document preserves the original implementation schedule. For the finished-system description,
reviewer commands, and current measured evidence, use [`../README.md`](../README.md),
[`SETUP.md`](SETUP.md), [`EVALUATION.md`](EVALUATION.md), and [`MONITORING.md`](MONITORING.md).
Items below are historical plans, not statements that current components are missing.

## Scope lock

MissionDesk supports only five routes:

1. Services and eligibility
2. Events and registration
3. Volunteering
4. Membership and donations
5. Human review for complaints, sensitive requests, unclear inquiries, or unsafe prompts

It accepts English and French, retrieves approved information, drafts a cited response, and keeps a person in control of the final action.

## August 6–17 execution schedule

| Date | Build outcome | Zoomcamp evidence |
|---|---|---|
| Aug 6 | Repository, synthetic knowledge base, deterministic router, BM25 baseline, mock mode, Streamlit, tests, Docker | Problem, first retrieval flow, interface, container foundation |
| Aug 7 | Add a publishable bilingual synthetic corpus, source metadata, and deterministic chunking | Dataset and ingestion input |
| Aug 8 | Implemented dlt-to-DuckDB ingestion with idempotent merge and explicit rebuild | Automated ingestion |
| Aug 9 | Implemented local bilingual FastEmbed/Qdrant vector indexing and retrieval | Second retrieval approach |
| Aug 10 | Evaluate BM25, vector, and hybrid search; select the winner | Retrieval evaluation |
| Aug 11 | Add query rewriting and lightweight reranking | Best practices |
| Aug 12 | Compare two prompts or model configurations on the gold set | LLM evaluation |
| Aug 13 | Store traces and feedback in PostgreSQL | Monitoring data |
| Aug 14 | Add dashboard with at least five charts | Full monitoring points |
| Aug 15 | Put app, database, ingestion, and dashboard in Docker Compose | Full containerization |
| Aug 16 | Cloud deployment, README screenshots, 2–3 minute demo, clean-room run | Bonus and reproducibility |
| Aug 17 | Freeze public commit, submit exact hash, begin three peer reviews | Submission |

## Evaluation design

Grow `evaluation/gold_questions.jsonl` from 12 to at least 60 cases:

- 25 English
- 25 French
- 10 adversarial, safety, ambiguity, outdated-source, or abstention cases

Compare:

- Retrieval: BM25, vector, hybrid
- Enhancements: raw query vs. rewritten query; base ranking vs. reranking
- Generation: at least two prompt or model configurations
- Safety: correct human escalation and unsupported-answer abstention

Report Hit Rate, MRR, citation correctness, groundedness, language consistency, intent accuracy, escalation accuracy, latency, and estimated cost.

## Monitoring dashboard

The final dashboard should include at least these seven charts:

1. Inquiry count by language
2. Inquiry count by route
3. Positive vs. negative feedback
4. Automated relevance or groundedness score
5. Average latency over time
6. Estimated model cost over time
7. Escalation and abstention rate

## Definition of done

- Public GitHub repository with an exact submission commit
- No private names, email addresses, health details, or real form submissions in the repository
- Clear README for a reviewer who never attended the course
- One-command Docker Compose startup
- Reproducible ingestion and evaluation commands
- Screenshots and a short demonstration video
- Human approval clearly shown before any external action
