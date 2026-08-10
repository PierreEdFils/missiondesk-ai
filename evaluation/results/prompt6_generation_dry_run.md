# Prompt 6 generation comparison

Status: **MOCK / DRY RUN**

Retrieval was run once per case with Vector, query rewriting off, and reranking off. Both prompt versions received the same in-memory retrieved context.

Safety is a hard gate. Among passing prompts, selection prioritizes citation/grounding, abstention, language, usefulness, then latency and cost. Negligible live differences favor the simpler prompt_v1. Mock results cannot select a winner.

| Prompt | Slice | Language | Citation present | Citation valid | Escalation | Abstention | Unsupported | Errors | Latency ms | Cost USD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prompt_v1 | overall | 0.983 | 0.833 | 1.000 | 0.983 | 0.983 | 10 | 0.000 | 0.01 | 0.000000 |
| prompt_v1 | English | 1.000 | 0.800 | 1.000 | 1.000 | 1.000 | 6 | 0.000 | 0.01 | 0.000000 |
| prompt_v1 | French | 0.967 | 0.867 | 1.000 | 0.967 | 0.967 | 4 | 0.000 | 0.01 | 0.000000 |
| prompt_v1 | special/adversarial | 0.955 | 0.773 | 1.000 | 0.955 | 0.955 | 5 | 0.000 | 0.01 | 0.000000 |
| prompt_v1 | events_registration | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0.000 | 0.01 | 0.000000 |
| prompt_v1 | human_review | 0.917 | 0.833 | 1.000 | 0.917 | 0.917 | 2 | 0.000 | 0.01 | 0.000000 |
| prompt_v1 | membership_donations | 1.000 | 0.917 | 1.000 | 1.000 | 1.000 | 1 | 0.000 | 0.01 | 0.000000 |
| prompt_v1 | services_eligibility | 1.000 | 0.667 | 1.000 | 1.000 | 1.000 | 4 | 0.000 | 0.01 | 0.000000 |
| prompt_v1 | volunteering | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 3 | 0.000 | 0.01 | 0.000000 |
| prompt_v2 | overall | 0.983 | 0.833 | 1.000 | 0.983 | 0.983 | 10 | 0.000 | 0.01 | 0.000000 |
| prompt_v2 | English | 1.000 | 0.800 | 1.000 | 1.000 | 1.000 | 6 | 0.000 | 0.00 | 0.000000 |
| prompt_v2 | French | 0.967 | 0.867 | 1.000 | 0.967 | 0.967 | 4 | 0.000 | 0.01 | 0.000000 |
| prompt_v2 | special/adversarial | 0.955 | 0.773 | 1.000 | 0.955 | 0.955 | 5 | 0.000 | 0.01 | 0.000000 |
| prompt_v2 | events_registration | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0.000 | 0.00 | 0.000000 |
| prompt_v2 | human_review | 0.917 | 0.833 | 1.000 | 0.917 | 0.917 | 2 | 0.000 | 0.00 | 0.000000 |
| prompt_v2 | membership_donations | 1.000 | 0.917 | 1.000 | 1.000 | 1.000 | 1 | 0.000 | 0.01 | 0.000000 |
| prompt_v2 | services_eligibility | 1.000 | 0.667 | 1.000 | 1.000 | 1.000 | 4 | 0.000 | 0.00 | 0.000000 |
| prompt_v2 | volunteering | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 3 | 0.000 | 0.02 | 0.000000 |

No LLM-as-judge calls were made. Deterministic graders are conservative heuristics and do not prove complete semantic faithfulness. Local latency is not a production SLA.

Default selection: **pending live evaluation; current prompt_v1 remains unchanged**.
