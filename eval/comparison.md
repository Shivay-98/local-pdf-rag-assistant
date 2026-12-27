# Evaluation Comparison: Vector Baseline vs Hybrid (BM25 + RRF)

- **Run timestamp (UTC):** 2026-12-27 13:54:27
- **Local LLM:** `phi4-mini` (`temperature=0.0`, `seed=42`)
- **Top-K:** 5 · **Questions:** 25 (10 Easy, 10 Hard, 5 Unanswerable)
- **Total runtime:** 1189.9 s

## Summary Metrics

| Metric | Vector (Baseline) | Hybrid (BM25 + RRF) | Delta |
| --- | ---: | ---: | ---: |
| Retrieval Hit@5 — All Answerable (20) | 90.0% | 100.0% | +10.0% |
| Retrieval Hit@5 — Easy (10) | 90.0% | 100.0% | +10.0% |
| Retrieval Hit@5 — Hard (10) | 90.0% | 100.0% | +10.0% |
| Multi-Page Recall@5 — All Answerable | 76.9% | 86.1% | +9.2% |
| Multi-Page Recall@5 — Hard (10) | 78.8% | 80.5% | +1.7% |
| Verified Citation Accuracy — Answerable (20) | 60.0% | 75.0% | +15.0% |
| Verified Citation Accuracy — Easy (10) | 40.0% | 60.0% | +20.0% |
| Verified Citation Accuracy — Hard (10) | 80.0% | 90.0% | +10.0% |
| Key-Term Coverage (proxy) — Answerable | 60.0% | 70.8% | +10.8% |
| Key-Term Coverage (proxy) — Hard (10) | 60.0% | 61.7% | +1.7% |
| Strict Refusal Accuracy — Unanswerable (5) | 100.0% | 100.0% | 0.0% |
| False Refusals on Answerable (lower is better) | 5 | 3 | -2 |
| Questions w/ Unverified Citations | 0 | 0 | 0 |
| Avg Latency (s) | 26.34 s | 21.25 s | -5.09 s |
| P95 Latency (s) | 44.2 s | 37.61 s | -6.59 s |
| Peak Python RAM (MB) | 649.0 MB | 207.8 MB | -441.2 MB |
| Peak Ollama RAM (MB) | 5646.1 MB | 4663.4 MB | -982.7 MB |

## 3 Worst Failures (Hybrid Mode)

### 1. E01 (easy)
- **Question:** What is the total number of credits proposed for the four-year B.Tech AI&DS program?
- **Expected pages:** `15;5` · **Retrieved:** `15;99;7;17;15` · **Cited:** `none`
- **Key-term recall:** `1.0` · **Refusal:** `False` · **Max cosine:** `0.6974`
- **Model answer:** 163

### 2. H09 (hard)
- **Question:** In Appendix II (Student Induction Program), what are the recommended hours for the three largest SIP modules, and what faculty-mentor and senior student-buddy ratios are specified?
- **Expected pages:** `151;152;153` · **Retrieved:** `152;153;147;147;154` · **Cited:** `none`
- **Key-term recall:** `0.0` · **Refusal:** `True` · **Max cosine:** `0.7299`
- **Model answer:** Not found in the provided document.

### 3. E05 (easy)
- **Question:** Which three Audit Courses are listed in the curriculum, in which semesters are they offered, and how many credits do they carry?
- **Expected pages:** `20` · **Retrieved:** `20;15;7;17;25` · **Cited:** `none`
- **Key-term recall:** `0.0` · **Refusal:** `True` · **Max cosine:** `0.7235`
- **Model answer:** Not found in the provided document.

> *Note:* Key-Term Coverage is a deterministic lexical proxy; verify semantic correctness against `eval/results_vector.csv` and `eval/results_hybrid.csv`.
