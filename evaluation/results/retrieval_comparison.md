# Retrieval strategy comparison

Evaluation date: 2026-08-10

The 60-case gold set and nonprofit corpus are entirely synthetic. Retrieval uses the gold language and route only to define an identical filtered search task for every backend; labels never influence indexing or ranking. Routing, language, and escalation are measured separately.

Primary metric: Hit Rate@3. Ties are resolved by MRR, Hit Rate@1, Hit Rate@5, then BM25 over vector over hybrid because the lexical backend has lower operational complexity, expected latency, and cache/index failure risk.

| Backend | Hit@1 | Hit@3 | Hit@5 | MRR | EN Hit@3 | FR Hit@3 | Special Hit@3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 0.800 | 1.000 | 1.000 | 0.897 | 1.000 | 1.000 | 1.000 |
| vector | 0.867 | 1.000 | 1.000 | 0.933 | 1.000 | 1.000 | 1.000 |
| hybrid | 0.767 | 1.000 | 1.000 | 0.878 | 1.000 | 1.000 | 1.000 |

Selected default: **vector**.

No second hybrid configuration was tested: the current architecture exposes one fixed, deterministic RRF configuration, and adding tunable fusion solely for this comparison would be an invasive redesign.

Limitations: the corpus is small, route and language filters leave at most three current source documents per slice, labels are document-level rather than passage-level, and synthetic questions do not represent production traffic. Measured wall-clock times are included in JSON for reproducibility context but are not stable enough to rank backends.

Rerun from the repository root:

```powershell
$env:MISSIONDESK_MODE = "mock"
.\.venv\Scripts\python.exe evaluation\compare_retrieval.py
```
