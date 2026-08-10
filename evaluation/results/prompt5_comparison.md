# Prompt 5 query rewriting and reranking comparison

Evaluation date: 2026-08-10

Frozen Prompt 4 dataset SHA256 (canonical LF): `302b9dd842ae004b5f19910d691f0249eb2a24b642bed25d9656f5a63d2dd7d8`

Decision policy was declared before execution: safety and base Hit@3 are hard gates; then MRR, Hit@1, Hit@5, and operational simplicity. An enhanced default must improve MRR by at least 0.010.

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR | EN Hit@3 | FR Hit@3 | Special Hit@3 | Mean latency/query (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 0.867 | 1.000 | 1.000 | 0.933 | 1.000 | 1.000 | 1.000 | 27.64 |
| rewrite_only | 0.767 | 1.000 | 1.000 | 0.883 | 1.000 | 1.000 | 1.000 | 71.36 |
| rerank_only | 0.683 | 1.000 | 1.000 | 0.839 | 1.000 | 1.000 | 1.000 | 58.08 |
| rewrite_and_rerank | 0.683 | 1.000 | 1.000 | 0.839 | 1.000 | 1.000 | 1.000 | 49.57 |

Safety regression: **PASS** (60 cases; 0 failures).

Selected configuration: **base** (rewrite OFF, rerank OFF).

No eligible enhanced configuration exceeded the base decision metrics.

The reranker requested at least 12 candidates (or four times final top_k), then rescored the available same-language/route documents with a deterministic lexical, phrase, and exact-number signal distinct from vector similarity. The small corpus may contain fewer documents than the requested pool.

Latency values are local wall-clock context, not production guarantees. Both the corpus and questions are synthetic; route/language slices are very small; relevance is document-level; and these results do not measure answer quality, user satisfaction, or production traffic.

Rerun from the repository root:

```powershell
$env:MISSIONDESK_MODE = "mock"
.\.venv\Scripts\python.exe evaluation\compare_prompt5.py
```
