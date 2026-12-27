"""Automated side-by-side evaluation runner: Vector vs Hybrid (BM25 + RRF).

Runs every question in eval/questions.json locally through phi4-mini and writes:
  - eval/results_vector.csv
  - eval/results_hybrid.csv
  - eval/comparison.md

Usage:
    python -m eval.run_eval
    python -m eval.run_eval --top-k 5
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import DEFAULT_TOP_K, EVAL_DIR, LLM_MODEL, REFUSAL_TEXT
from src.rag import LocalRAGPipeline

QUESTIONS_PATH = EVAL_DIR / "questions.json"
CSV_VECTOR_PATH = EVAL_DIR / "results_vector.csv"
CSV_HYBRID_PATH = EVAL_DIR / "results_hybrid.csv"
COMPARISON_MD_PATH = EVAL_DIR / "comparison.md"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _keyword_recall(answer: str, keywords: list[str]) -> float | None:
    if not keywords:
        return None
    low = answer.lower()
    hits = sum(1 for kw in keywords if kw.lower() in low)
    return round(hits / len(keywords), 3)


def _score_row(item: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
    category = item["category"]
    expected_pages = [int(p) for p in item.get("expected_page", [])]
    expected_set = set(expected_pages)
    retrieved_pages = [int(s["page"]) for s in res["sources"]]
    retrieved_set = set(retrieved_pages)
    cited_pages = [int(p) for p in res.get("cited_pages", [])]
    cited_set = set(cited_pages)
    unverified = [int(p) for p in res.get("unverified_citations", [])]
    is_refusal = bool(res.get("is_refusal"))
    answer = res["answer"]

    if category == "unanswerable":
        retrieval_hit = None
        page_recall = None
        exact_refusal = answer.strip() == REFUSAL_TEXT
        citation_valid = exact_refusal
        kw_recall = None
    else:
        retrieval_hit = bool(expected_set & retrieved_set)
        page_recall = round(len(expected_set & retrieved_set) / len(expected_set), 3) if expected_set else None
        exact_refusal = False
        citation_valid = (not is_refusal) and bool(cited_set & expected_set) and not unverified
        kw_recall = _keyword_recall(answer, item.get("expected_keywords", []))

    return {
        "id": item["id"],
        "category": category,
        "question": item["question"],
        "expected_answer": item["expected_answer"],
        "expected_pages": ";".join(str(p) for p in expected_pages),
        "answer": answer.replace("\r\n", " ").replace("\n", " | "),
        "retrieved_pages": ";".join(str(p) for p in retrieved_pages),
        "cited_pages": ";".join(str(p) for p in cited_pages),
        "unverified_citations": ";".join(str(p) for p in unverified),
        "is_refusal": is_refusal,
        "strict_refusal_pass": exact_refusal if category == "unanswerable" else "",
        "guardrail_triggered": bool(res.get("guardrail_triggered")),
        "max_cosine_sim": res.get("max_cosine_sim", 0.0),
        "retrieval_hit_at_k": "" if retrieval_hit is None else retrieval_hit,
        "page_recall_at_k": "" if page_recall is None else page_recall,
        "citation_valid": citation_valid,
        "keyword_recall": "" if kw_recall is None else kw_recall,
        "latency_sec": res["latency_sec"],
        "retrieval_latency_sec": res.get("retrieval_latency_sec", 0.0),
        "generation_latency_sec": res.get("generation_latency_sec", 0.0),
        "memory_mb": res["memory_mb"],
        "ollama_memory_mb": res.get("ollama_memory_mb", 0.0),
    }


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in rows if r["category"] != "unanswerable"]
    easy = [r for r in rows if r["category"] == "easy"]
    hard = [r for r in rows if r["category"] == "hard"]
    unans = [r for r in rows if r["category"] == "unanswerable"]

    def rate(subset: list[dict[str, Any]], key: str) -> float:
        if not subset:
            return 0.0
        return round(100.0 * sum(1 for r in subset if r[key] is True) / len(subset), 1)

    def mean_field(subset: list[dict[str, Any]], key: str) -> float:
        vals = [float(r[key]) for r in subset if r[key] != ""]
        return round(statistics.mean(vals), 3) if vals else 0.0

    latencies = [float(r["latency_sec"]) for r in rows]
    py_rams = [float(r["memory_mb"]) for r in rows]
    ol_rams = [float(r["ollama_memory_mb"]) for r in rows]

    return {
        "hit_all": rate(answerable, "retrieval_hit_at_k"),
        "hit_easy": rate(easy, "retrieval_hit_at_k"),
        "hit_hard": rate(hard, "retrieval_hit_at_k"),
        "page_recall_all": round(100.0 * mean_field(answerable, "page_recall_at_k"), 1),
        "page_recall_hard": round(100.0 * mean_field(hard, "page_recall_at_k"), 1),
        "cite_acc_answerable": rate(answerable, "citation_valid"),
        "cite_acc_easy": rate(easy, "citation_valid"),
        "cite_acc_hard": rate(hard, "citation_valid"),
        "kw_recall_all": round(100.0 * mean_field(answerable, "keyword_recall"), 1),
        "kw_recall_easy": round(100.0 * mean_field(easy, "keyword_recall"), 1),
        "kw_recall_hard": round(100.0 * mean_field(hard, "keyword_recall"), 1),
        "refusal_strict": rate(unans, "strict_refusal_pass"),
        "false_refusals": sum(1 for r in answerable if r["is_refusal"]),
        "unverified_cite_count": sum(1 for r in rows if r["unverified_citations"]),
        "latency_mean": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "latency_p95": round(_percentile(latencies, 0.95), 2),
        "peak_python_mb": round(max(py_rams), 1) if py_rams else 0.0,
        "peak_ollama_mb": round(max(ol_rams), 1) if ol_rams else 0.0,
    }


def _find_worst_failures(rows: list[dict[str, Any]], limit: int = 3) -> list[dict[str, Any]]:
    scored: list[tuple[tuple[int, float, float], dict[str, Any]]] = []
    for r in rows:
        is_fail = False
        severity = 0
        if r["category"] == "unanswerable" and r["strict_refusal_pass"] is not True:
            is_fail = True
            severity = 3  # hallucination on unanswerable is highest severity
        elif r["category"] != "unanswerable":
            if r["unverified_citations"]:
                is_fail = True
                severity = 3
            elif r["is_refusal"]:
                is_fail = True
                severity = 2
            elif r["retrieval_hit_at_k"] is not True or r["citation_valid"] is not True:
                is_fail = True
                severity = 2
            elif r["keyword_recall"] != "" and float(r["keyword_recall"]) < 0.6:
                is_fail = True
                severity = 1
        if is_fail:
            kw_val = float(r["keyword_recall"]) if r["keyword_recall"] != "" else 0.0
            rec_val = float(r["page_recall_at_k"]) if r["page_recall_at_k"] != "" else 0.0
            scored.append(((-severity, rec_val, kw_val), r))
    scored.sort(key=lambda pair: pair[0])
    return [r for _, r in scored[:limit]]


def _build_comparison_md(
    vec_rows: list[dict[str, Any]],
    hyb_rows: list[dict[str, Any]],
    top_k: int,
    elapsed_sec: float,
) -> str:
    v = _summarize(vec_rows)
    h = _summarize(hyb_rows)

    def delta(a: float, b: float, suffix: str = "%") -> str:
        d = round(b - a, 2)
        sign = "+" if d > 0 else ""
        return f"{sign}{d}{suffix}"

    lines = [
        "# Evaluation Comparison: Vector Baseline vs Hybrid (BM25 + RRF)",
        "",
        f"- **Run timestamp (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Local LLM:** `{LLM_MODEL}` (`temperature=0.0`, `seed=42`)",
        f"- **Top-K:** {top_k} · **Questions:** {len(vec_rows)} (10 Easy, 10 Hard, 5 Unanswerable)",
        f"- **Total runtime:** {elapsed_sec:.1f} s",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Vector (Baseline) | Hybrid (BM25 + RRF) | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Retrieval Hit@{top_k} — All Answerable (20) | {v['hit_all']}% | {h['hit_all']}% | {delta(v['hit_all'], h['hit_all'])} |",
        f"| Retrieval Hit@{top_k} — Easy (10) | {v['hit_easy']}% | {h['hit_easy']}% | {delta(v['hit_easy'], h['hit_easy'])} |",
        f"| Retrieval Hit@{top_k} — Hard (10) | {v['hit_hard']}% | {h['hit_hard']}% | {delta(v['hit_hard'], h['hit_hard'])} |",
        f"| Multi-Page Recall@{top_k} — All Answerable | {v['page_recall_all']}% | {h['page_recall_all']}% | {delta(v['page_recall_all'], h['page_recall_all'])} |",
        f"| Multi-Page Recall@{top_k} — Hard (10) | {v['page_recall_hard']}% | {h['page_recall_hard']}% | {delta(v['page_recall_hard'], h['page_recall_hard'])} |",
        f"| Verified Citation Accuracy — Answerable (20) | {v['cite_acc_answerable']}% | {h['cite_acc_answerable']}% | {delta(v['cite_acc_answerable'], h['cite_acc_answerable'])} |",
        f"| Verified Citation Accuracy — Easy (10) | {v['cite_acc_easy']}% | {h['cite_acc_easy']}% | {delta(v['cite_acc_easy'], h['cite_acc_easy'])} |",
        f"| Verified Citation Accuracy — Hard (10) | {v['cite_acc_hard']}% | {h['cite_acc_hard']}% | {delta(v['cite_acc_hard'], h['cite_acc_hard'])} |",
        f"| Key-Term Coverage (proxy) — Answerable | {v['kw_recall_all']}% | {h['kw_recall_all']}% | {delta(v['kw_recall_all'], h['kw_recall_all'])} |",
        f"| Key-Term Coverage (proxy) — Hard (10) | {v['kw_recall_hard']}% | {h['kw_recall_hard']}% | {delta(v['kw_recall_hard'], h['kw_recall_hard'])} |",
        f"| Strict Refusal Accuracy — Unanswerable (5) | {v['refusal_strict']}% | {h['refusal_strict']}% | {delta(v['refusal_strict'], h['refusal_strict'])} |",
        f"| False Refusals on Answerable (lower is better) | {v['false_refusals']} | {h['false_refusals']} | {delta(v['false_refusals'], h['false_refusals'], '')} |",
        f"| Questions w/ Unverified Citations | {v['unverified_cite_count']} | {h['unverified_cite_count']} | {delta(v['unverified_cite_count'], h['unverified_cite_count'], '')} |",
        f"| Avg Latency (s) | {v['latency_mean']} s | {h['latency_mean']} s | {delta(v['latency_mean'], h['latency_mean'], ' s')} |",
        f"| P95 Latency (s) | {v['latency_p95']} s | {h['latency_p95']} s | {delta(v['latency_p95'], h['latency_p95'], ' s')} |",
        f"| Peak Python RAM (MB) | {v['peak_python_mb']} MB | {h['peak_python_mb']} MB | {delta(v['peak_python_mb'], h['peak_python_mb'], ' MB')} |",
        f"| Peak Ollama RAM (MB) | {v['peak_ollama_mb']} MB | {h['peak_ollama_mb']} MB | {delta(v['peak_ollama_mb'], h['peak_ollama_mb'], ' MB')} |",
        "",
        "## 3 Worst Failures (Hybrid Mode)",
        "",
    ]

    failures = _find_worst_failures(hyb_rows, limit=3)
    if not failures:
        lines.append("No automatic failure criteria triggered in Hybrid mode — inspect CSV rows manually for nuance.")
    else:
        for idx, f in enumerate(failures, start=1):
            ans_preview = f["answer"][:260] + ("..." if len(f["answer"]) > 260 else "")
            lines.extend(
                [
                    f"### {idx}. {f['id']} ({f['category']})",
                    f"- **Question:** {f['question']}",
                    f"- **Expected pages:** `{f['expected_pages'] or 'none (unanswerable)'}` · **Retrieved:** `{f['retrieved_pages']}` · **Cited:** `{f['cited_pages'] or 'none'}`",
                    f"- **Key-term recall:** `{f['keyword_recall']}` · **Refusal:** `{f['is_refusal']}` · **Max cosine:** `{f['max_cosine_sim']}`",
                    f"- **Model answer:** {ans_preview}",
                    "",
                ]
            )

    lines.append(
        "> *Note:* Key-Term Coverage is a deterministic lexical proxy; verify semantic correctness against `eval/results_vector.csv` and `eval/results_hybrid.csv`."
    )
    return "\n".join(lines) + "\n"


def run_evaluation(top_k: int = DEFAULT_TOP_K, use_guardrail: bool = True) -> None:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    print(f"[eval] Loaded {len(questions)} questions from eval/questions.json")

    pipeline = LocalRAGPipeline()
    pipeline.load()
    # Warm up embedding + ChromaDB + BM25 once so Q1 latency is not skewed by model init.
    pipeline.retrieve("total credits B.Tech AI&DS", mode="hybrid", top_k=top_k)

    t_all = time.perf_counter()
    results_by_mode: dict[str, list[dict[str, Any]]] = {}

    for mode in ("vector", "hybrid"):
        print(f"\n[eval] Running mode='{mode}' (top_k={top_k}, guardrail={use_guardrail})...", flush=True)
        rows: list[dict[str, Any]] = []
        for idx, item in enumerate(questions, start=1):
            res = pipeline.ask(
                item["question"],
                mode=mode,
                top_k=top_k,
                use_guardrail=use_guardrail,
            )
            row = _score_row(item, res)
            rows.append(row)
            status_tag = (
                f"REFUSE={'OK' if row['strict_refusal_pass'] else 'FAIL'}"
                if item["category"] == "unanswerable"
                else f"hit={row['retrieval_hit_at_k']} cite={row['citation_valid']} kw={row['keyword_recall']}"
            )
            print(
                f"  [{idx:02d}/{len(questions)}] {item['id']} ({item['category']:<12}) "
                f"{status_tag} | {row['latency_sec']:.2f}s | py={row['memory_mb']:.0f}MB | ol={row['ollama_memory_mb']:.0f}MB",
                flush=True,
            )
        results_by_mode[mode] = rows
        # Save each mode immediately once completed.
        _write_csv(rows, CSV_VECTOR_PATH if mode == "vector" else CSV_HYBRID_PATH)

    elapsed = time.perf_counter() - t_all
    md = _build_comparison_md(
        results_by_mode["vector"],
        results_by_mode["hybrid"],
        top_k=top_k,
        elapsed_sec=elapsed,
    )
    COMPARISON_MD_PATH.write_text(md, encoding="utf-8")

    print("\n" + md, flush=True)
    print(
        f"[eval] Exported:\n  - {CSV_VECTOR_PATH.name}\n  - {CSV_HYBRID_PATH.name}\n  - {COMPARISON_MD_PATH.name}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 25-question Vector vs Hybrid RAG evaluation.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Passages retrieved per query.")
    parser.add_argument(
        "--no-guardrail",
        action="store_true",
        help="Disable cosine-similarity refusal floor (rely strictly on prompt refusal).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(top_k=args.top_k, use_guardrail=not args.no_guardrail)
