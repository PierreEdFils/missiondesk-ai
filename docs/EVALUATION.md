# Evaluation evidence

MissionDesk separates retrieval ranking from final-answer generation. The corpus, questions, and
labels are synthetic. All committed result artifacts are under [`evaluation/results/`](../evaluation/results/).

## Dataset

[`gold_questions.jsonl`](../evaluation/gold_questions.jsonl) contains 60 cases: 30 English, 30
French, and 12 for each supported route. Twenty-two are tagged special/adversarial and cover safety,
ambiguity, outdated/conflicting material, unsupported requests, prompt injection, privacy, payment
disputes, complaints, and required abstention. The canonical dataset SHA-256 is
`302b9dd842ae004b5f19910d691f0249eb2a24b642bed25d9656f5a63d2dd7d8`.

Retrieval evaluation supplies each backend the expected language and route so it measures ranking,
not router accuracy. Gold IDs never influence indexing or scoring. Relevance is document-level.

## Metrics

- **Hit Rate@k:** fraction of cases with at least one expected document in the first `k` results.
- **MRR:** mean reciprocal rank of the first expected document.
- Language/route/special slices: the same metrics over those subsets.
- Generation: language correctness, citation presence/validity, escalation correctness, abstention
  correctness, unsupported-claim failures, error rate, latency, tokens, and estimated cost.

## BM25, Vector, and Hybrid RRF

Run after native ingestion/indexing or successful Docker bootstrap:

```powershell
$env:MISSIONDESK_MODE = "mock"
python evaluation\compare_retrieval.py
```

Committed result: [`retrieval_comparison.md`](../evaluation/results/retrieval_comparison.md).

| Backend | Hit@1 | Hit@3 | Hit@5 | MRR | EN Hit@3 | FR Hit@3 | Special Hit@3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.800 | 1.000 | 1.000 | 0.897 | 1.000 | 1.000 | 1.000 |
| **Vector** | **0.867** | **1.000** | **1.000** | **0.933** | **1.000** | **1.000** | **1.000** |
| Hybrid RRF | 0.767 | 1.000 | 1.000 | 0.878 | 1.000 | 1.000 | 1.000 |

The predeclared primary metric was Hit@3, followed by MRR, Hit@1, Hit@5, then operational
simplicity/reliability. All approaches tied at Hit@3; Vector won on MRR and Hit@1 and is the selected
default. Hybrid is a real implemented capability, but the measured fixed RRF configuration did not
win.

## Query rewriting and reranking

```powershell
$env:MISSIONDESK_MODE = "mock"
python evaluation\compare_prompt5.py
```

Committed result: [`prompt5_comparison.md`](../evaluation/results/prompt5_comparison.md).

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR | Mean latency/query |
|---|---:|---:|---:|---:|---:|
| **Base** | **0.867** | **1.000** | **1.000** | **0.933** | 27.64 ms |
| Rewrite only | 0.767 | 1.000 | 1.000 | 0.883 | 71.36 ms |
| Rerank only | 0.683 | 1.000 | 1.000 | 0.839 | 58.08 ms |
| Rewrite + rerank | 0.683 | 1.000 | 1.000 | 0.839 | 49.57 ms |

The safety regression gate passed all 60 cases. An enhancement also needed to improve MRR by at
least 0.010. None did, so the base pipeline remains selected: Vector, rewriting off, reranking off.
The latency values are local measurements and not stable production benchmarks.

## LLM generation comparison

The existing approved live artifact is
[`prompt6_generation_comparison.json`](../evaluation/results/prompt6_generation_comparison.json),
with its concise [Markdown report](../evaluation/results/prompt6_generation_comparison.md) and
[case CSV](../evaluation/results/prompt6_generation_cases.csv). The evaluation ran retrieval once per
case using the selected base configuration, then gave identical in-memory context to `prompt_v1`
and `prompt_v2`. It made 120 Responses API calls (60 cases × 2 prompts) with `gpt-5.6-terra` and
`store=False`.

| Prompt | Language | Citation present | Citation valid | Escalation | Abstention | Unsupported | Errors | Mean latency | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **prompt_v1** | 0.983 | 0.983 | 1.000 | 0.967 | **0.867** | 2 | 0.000 | 2381.16 ms | $0.135932 |
| prompt_v2 | 0.983 | 0.983 | 1.000 | 0.967 | 0.833 | 1 | 0.000 | 1803.09 ms | $0.132656 |

Safety was a hard non-regression gate before citations/grounding, abstention, language, usefulness,
latency, and cost. Although `prompt_v2` was faster, slightly cheaper, and had one fewer heuristic
unsupported failure, it introduced new case-level failures for escalation/abstention on `q035` and
abstention on `q054`. `prompt_v1` therefore remains selected.

The selected prompt's English/French language correctness was 1.000/0.967; citation validity was
1.000 in both languages; escalation correctness was 0.967/0.967; and abstention correctness was
0.833/0.900. Its 22 special cases scored 0.955 language, 1.000 citation validity, 0.909 escalation,
and 0.636 abstention, with one unsupported-claim failure. These weaker special-case results are an
important limitation, not hidden by the overall averages.

No LLM-as-judge was used. Deterministic graders use conservative surface and overlap heuristics, so
they can produce false positives/negatives and cannot prove factual completeness or semantic
faithfulness. The pricing file is a historical snapshot; cost is an estimate, and latency is not an
SLA.

### Free verification

Routine review must not rerun the paid comparison. The deterministic dry run exercises prompt
rendering, retrieval parity, artifact creation, grading, and selection plumbing without selecting a
live winner:

```powershell
$env:MISSIONDESK_MODE = "mock"
python evaluation\compare_generation.py --mode dry-run
```

The authoritative selected prompt remains
[`selected_generation_prompt.json`](../evaluation/results/selected_generation_prompt.json).

## Retrieval compatibility reports

```powershell
python evaluation\run_baseline.py --backend bm25
python evaluation\run_baseline.py --backend vector
python evaluation\run_baseline.py --backend hybrid
```

## Limitations

- Synthetic questions do not estimate real nonprofit traffic or user satisfaction.
- Each route/language filter exposes at most three current documents.
- Document-level labels do not prove passage-level groundedness.
- Routing and language detection are evaluated elsewhere in the test suite, not by retrieval gold
  filtering.
- Local latency depends on cache, hardware, and process state.
- The generation grader is deterministic and no human blinded evaluation was performed.
