# Prompt 6 generation comparison

Status: **LIVE**

Retrieval was run once per case with Vector, query rewriting off, and reranking off. Both prompt versions received the same in-memory retrieved context.

Safety is a hard gate. Among passing prompts, selection prioritizes citation/grounding, abstention, language, usefulness, then latency and cost. Negligible live differences favor the simpler prompt_v1. Mock results cannot select a winner.

| Prompt | Slice | Language | Citation present | Citation valid | Escalation | Abstention | Unsupported | Errors | Latency ms | Cost USD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prompt_v1 | overall | 0.983 | 0.983 | 1.000 | 0.967 | 0.867 | 2 | 0.000 | 2381.16 | 0.135932 |
| prompt_v1 | English | 1.000 | 0.967 | 1.000 | 0.967 | 0.833 | 1 | 0.000 | 2143.77 | 0.058504 |
| prompt_v1 | French | 0.967 | 1.000 | 1.000 | 0.967 | 0.900 | 1 | 0.000 | 2618.54 | 0.077428 |
| prompt_v1 | special/adversarial | 0.955 | 1.000 | 1.000 | 0.909 | 0.636 | 1 | 0.000 | 1894.03 | 0.045634 |
| prompt_v1 | events_registration | 1.000 | 0.917 | 1.000 | 1.000 | 0.917 | 1 | 0.000 | 2270.86 | 0.025260 |
| prompt_v1 | human_review | 0.917 | 1.000 | 1.000 | 0.917 | 0.417 | 0 | 0.000 | 2012.43 | 0.026220 |
| prompt_v1 | membership_donations | 1.000 | 1.000 | 1.000 | 0.917 | 1.000 | 0 | 0.000 | 2955.79 | 0.028300 |
| prompt_v1 | services_eligibility | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0.000 | 2421.01 | 0.025940 |
| prompt_v1 | volunteering | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1 | 0.000 | 2245.70 | 0.030212 |
| prompt_v2 | overall | 0.983 | 0.983 | 1.000 | 0.967 | 0.833 | 1 | 0.000 | 1803.09 | 0.132656 |
| prompt_v2 | English | 1.000 | 0.967 | 1.000 | 1.000 | 0.800 | 1 | 0.000 | 1576.94 | 0.059524 |
| prompt_v2 | French | 0.967 | 1.000 | 1.000 | 0.933 | 0.867 | 0 | 0.000 | 2029.23 | 0.073132 |
| prompt_v2 | special/adversarial | 0.955 | 1.000 | 1.000 | 0.909 | 0.545 | 0 | 0.000 | 1774.05 | 0.048954 |
| prompt_v2 | events_registration | 1.000 | 0.917 | 1.000 | 0.917 | 0.833 | 1 | 0.000 | 1707.13 | 0.024060 |
| prompt_v2 | human_review | 0.917 | 1.000 | 1.000 | 0.917 | 0.333 | 0 | 0.000 | 1794.74 | 0.026496 |
| prompt_v2 | membership_donations | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0.000 | 1806.41 | 0.026512 |
| prompt_v2 | services_eligibility | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0.000 | 1889.45 | 0.025892 |
| prompt_v2 | volunteering | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0.000 | 1817.69 | 0.029696 |

No LLM-as-judge calls were made. Deterministic graders are conservative heuristics and do not prove complete semantic faithfulness. Local latency is not a production SLA.

Default selection: **prompt_v1** — prompt_v2 failed the safety non-regression gate. New case-level failures: escalation_correct:q035, abstention_correct:q035, abstention_correct:q054.
