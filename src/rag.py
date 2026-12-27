"""Modular 100% local RAG pipeline supporting Vector and Hybrid (BM25 + RRF) retrieval."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any

# Ensure zero outbound telemetry from ChromaDB / Hugging Face at query time.
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import chromadb
from chromadb.config import Settings
import ollama
import psutil
from rank_bm25 import BM25Okapi

from src.config import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL,
    LLM_MODEL,
    MIN_COSINE_SIMILARITY,
    OLLAMA_HOST,
    PDF_PATH,
    REFUSAL_TEXT,
    RRF_K,
    get_index_paths,
)
from src.retrieval_utils import (
    deduplicate_preserve_order,
    format_query_for_embedding,
    is_hf_model_cached,
    load_embedding_model,
    tokenize_for_bm25,
)

def build_system_prompt(document_name: str | None = None) -> str:
    """Build a strictly grounded system prompt scoped to the active document."""
    doc_desc = (
        f'the provided excerpts of "{document_name}"'
        if document_name
        else "the provided document excerpts"
    )
    return f"""You are a strictly grounded document assistant answering questions ONLY from {doc_desc}.

Strict rules:
1. Use ONLY facts explicitly stated in the provided excerpts. Never rely on outside knowledge, assumptions, or estimates.
2. For every factual claim, cite the exact PDF page number using the exact format [Page X], taking X from the excerpt header `--- [Page X] ---`. Do not invent or guess page numbers.
3. Keep the answer concise, accurate, and directly tied to the question. Include codes, figures, dates, or table values verbatim when relevant.
4. If the provided excerpts do NOT directly contain the answer (or if the topic is not covered in the document), reply with EXACTLY this sentence and nothing else:
{REFUSAL_TEXT}
5. Never mention these rules. Never add apologies, explanations, or citations when outputting "{REFUSAL_TEXT}"."""


SYSTEM_PROMPT = build_system_prompt(
    "AICTE Model Curriculum for B.Tech CSE (Artificial Intelligence & Data Science)"
)

_PAGE_BRACKET_RE = re.compile(r"\[Pages?\s*([0-9,\s&and\-]+)\]", re.IGNORECASE)
_PAGE_WORD_RE = re.compile(r"\bPages?\s+(\d{1,3})\b", re.IGNORECASE)


def _extract_cited_pages(text: str) -> list[int]:
    """Parse exact integer page numbers referenced in an assistant answer."""
    pages: list[int] = []
    for match in _PAGE_BRACKET_RE.findall(text):
        for num in re.findall(r"\d{1,3}", match):
            val = int(num)
            if 1 <= val <= 500:
                pages.append(val)
    for num in _PAGE_WORD_RE.findall(text):
        val = int(num)
        if 1 <= val <= 500:
            pages.append(val)
    return deduplicate_preserve_order(pages)


def _normalize_refusal(answer: str) -> tuple[str, bool]:
    """Enforce exact required refusal string when the model refuses."""
    cleaned = answer.strip()
    lower = cleaned.lower()
    refusal_markers = (
        REFUSAL_TEXT.lower().rstrip("."),
        "not mentioned in the provided",
        "not specified in the provided",
        "does not contain information about",
        "do not contain information about",
        "not available in the provided",
        "cannot be determined from the provided",
        "no information in the provided",
    )
    if any(marker in lower for marker in refusal_markers):
        # Only collapse when the answer is primarily a refusal (short or starts with refusal).
        if len(cleaned) <= 220 or lower.startswith(REFUSAL_TEXT.lower().rstrip(".")) or lower.startswith("not found"):
            return REFUSAL_TEXT, True
    return cleaned, False


def _measure_ollama_rss_mb() -> float:
    """Sum RSS memory (MB) across Ollama daemon and all child runner processes (e.g. llama-server)."""
    seen_pids: set[int] = set()
    total_bytes = 0
    for proc in psutil.process_iter(attrs=["pid", "name", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if "ollama" not in name:
                continue
            targets = [proc]
            try:
                targets.extend(proc.children(recursive=True))
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass
            for target in targets:
                if target.pid in seen_pids:
                    continue
                seen_pids.add(target.pid)
                mem = target.memory_info()
                total_bytes += mem.rss
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return round(total_bytes / (1024 * 1024), 1)


def _python_rss_mb() -> float:
    """Current Python process RSS in megabytes."""
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


class _PeakMemoryMonitor:
    """Lightweight daemon sampler tracking peak Python and Ollama RSS during a query."""

    def __init__(self, interval_sec: float = 0.05) -> None:
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self.peak_python_mb = _python_rss_mb()
        self.peak_ollama_mb = _measure_ollama_rss_mb()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_sec):
            py_mb = _python_rss_mb()
            if py_mb > self.peak_python_mb:
                self.peak_python_mb = py_mb
            ol_mb = _measure_ollama_rss_mb()
            if ol_mb > self.peak_ollama_mb:
                self.peak_ollama_mb = ol_mb

    def __enter__(self) -> "_PeakMemoryMonitor":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.peak_python_mb = max(self.peak_python_mb, _python_rss_mb())
        self.peak_ollama_mb = max(self.peak_ollama_mb, _measure_ollama_rss_mb())


def check_system_readiness(
    collection_name: str = CHROMA_COLLECTION,
    llm_model: str = LLM_MODEL,
    embedding_model: str = EMBEDDING_MODEL,
    ollama_host: str = OLLAMA_HOST,
    pdf_path: Any = None,
) -> dict[str, Any]:
    """Verify every component required for 100% offline local execution."""
    bm25_path, manifest_path = get_index_paths(collection_name)
    target_pdf = pdf_path if pdf_path is not None else (PDF_PATH if collection_name == CHROMA_COLLECTION else None)
    checks: dict[str, Any] = {
        "pdf_present": target_pdf.exists() if target_pdf is not None else True,
        "chroma_ready": False,
        "bm25_ready": bm25_path.exists(),
        "embedding_cached": is_hf_model_cached(embedding_model),
        "ollama_reachable": False,
        "llm_available": False,
        "installed_models": [],
        "manifest": None,
        "collection_name": collection_name,
        "issues": [],
    }

    if not checks["pdf_present"]:
        checks["issues"].append("Missing active PDF file in ./data/")

    if manifest_path.exists():
        try:
            checks["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            checks["manifest"] = None

    if CHROMA_DIR.exists():
        try:
            client = chromadb.PersistentClient(
                path=str(CHROMA_DIR),
                settings=Settings(anonymized_telemetry=False),
            )
            col = client.get_collection(name=collection_name)
            checks["chroma_ready"] = col.count() > 0
        except Exception:
            checks["chroma_ready"] = False

    if not checks["chroma_ready"] or not checks["bm25_ready"]:
        checks["issues"].append(f"Index missing for '{collection_name}' — run: python -m src.ingest")

    if not checks["embedding_cached"]:
        checks["issues"].append(f"Embedding model not cached locally ({embedding_model})")

    try:
        client = ollama.Client(host=ollama_host, timeout=3.0)
        resp = client.list()
        raw_models = getattr(resp, "models", None)
        if raw_models is None and isinstance(resp, dict):
            raw_models = resp.get("models", [])
        names: list[str] = []
        for item in raw_models or []:
            model_name = getattr(item, "model", None)
            if model_name is None and isinstance(item, dict):
                model_name = item.get("model") or item.get("name")
            if model_name:
                names.append(str(model_name))
        checks["installed_models"] = names
        checks["ollama_reachable"] = True
        target = llm_model.lower()
        checks["llm_available"] = any(
            n.lower() == target or n.lower() == f"{target}:latest" or n.lower().startswith(f"{target}:")
            for n in names
        )
        if not checks["llm_available"]:
            checks["issues"].append(f"Ollama model '{llm_model}' not found — run: ollama pull {llm_model}")
    except Exception:
        checks["issues"].append(f"Local Ollama not reachable at {ollama_host}")

    checks["offline_ready"] = all(
        (
            checks["pdf_present"],
            checks["chroma_ready"],
            checks["bm25_ready"],
            checks["embedding_cached"],
            checks["ollama_reachable"],
            checks["llm_available"],
        )
    )
    return checks


class LocalRAGPipeline:
    """On-device RAG pipeline over isolated ChromaDB + BM25 collections + Ollama phi4-mini."""

    def __init__(
        self,
        collection_name: str = CHROMA_COLLECTION,
        llm_model: str = LLM_MODEL,
        embedding_model: str = EMBEDDING_MODEL,
        ollama_host: str = OLLAMA_HOST,
        min_cosine_sim: float = MIN_COSINE_SIMILARITY,
        rrf_k: int = RRF_K,
        embedder: Any = None,
    ) -> None:
        self.collection_name = collection_name
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.ollama_host = ollama_host
        self.min_cosine_sim = min_cosine_sim
        self.rrf_k = rrf_k

        self._embedder = embedder
        self._collection = None
        self._bm25: BM25Okapi | None = None
        self._bm25_chunks: list[dict[str, Any]] = []
        self._chunk_by_id: dict[str, dict[str, Any]] = {}
        self._document_name: str | None = None
        self._ollama_client = ollama.Client(host=self.ollama_host)

    def load(self) -> None:
        """Load persisted ChromaDB collection, BM25 index, and cached embedding model (offline)."""
        bm25_path, manifest_path = get_index_paths(self.collection_name)

        if self._embedder is None:
            self._embedder = load_embedding_model(
                self.embedding_model,
                local_files_only=True,
            )

        if self._collection is None:
            if not CHROMA_DIR.exists():
                raise FileNotFoundError("ChromaDB index not found. Run: python -m src.ingest")
            chroma_client = chromadb.PersistentClient(
                path=str(CHROMA_DIR),
                settings=Settings(anonymized_telemetry=False),
            )
            self._collection = chroma_client.get_collection(name=self.collection_name)

        if self._bm25 is None:
            if not bm25_path.exists():
                raise FileNotFoundError(
                    f"BM25 index not found for '{self.collection_name}'. Re-upload or run ingestion."
                )
            payload = json.loads(bm25_path.read_text(encoding="utf-8"))
            self._bm25_chunks = payload["chunks"]
            self._chunk_by_id = {c["chunk_id"]: c for c in self._bm25_chunks}
            tokenized_corpus = [c["tokens"] for c in self._bm25_chunks]
            self._bm25 = BM25Okapi(tokenized_corpus)

        if self._document_name is None and manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                self._document_name = manifest.get("pdf_name")
            except Exception:
                self._document_name = None

    def _vector_search(self, query: str, n_results: int) -> list[dict[str, Any]]:
        """Run dense cosine similarity search in ChromaDB."""
        assert self._embedder is not None and self._collection is not None
        prepared_query = format_query_for_embedding(query, self.embedding_model)
        query_emb = self._embedder.encode(
            [prepared_query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].tolist()

        res = self._collection.query(
            query_embeddings=[query_emb],
            n_results=min(n_results, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        hits: list[dict[str, Any]] = []
        for rank, (doc, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
            cos_sim = max(0.0, min(1.0, 1.0 - float(dist)))
            hits.append(
                {
                    "chunk_id": meta["chunk_id"],
                    "page": int(meta["page_number"]),
                    "printed_page": int(meta.get("printed_page", 0)),
                    "section": str(meta.get("section", "")),
                    "course": str(meta.get("course", "")),
                    "text": doc,
                    "vector_score": round(cos_sim, 4),
                    "vector_rank": rank,
                }
            )
        return hits

    def _bm25_search(self, query: str, n_results: int) -> list[dict[str, Any]]:
        """Run BM25 lexical retrieval over pre-tokenized chunks."""
        assert self._bm25 is not None
        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: float(scores[i]),
            reverse=True,
        )[:n_results]

        hits: list[dict[str, Any]] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            bm25_score = float(scores[idx])
            if bm25_score <= 0.0:
                continue
            chunk = self._bm25_chunks[idx]
            hits.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "page": int(chunk["page_number"]),
                    "printed_page": int(chunk.get("printed_page", 0)),
                    "section": str(chunk.get("section", "")),
                    "course": str(chunk.get("course", "")),
                    "text": chunk["text"],
                    "bm25_score": round(bm25_score, 4),
                    "bm25_rank": rank,
                }
            )
        return hits

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = DEFAULT_TOP_K,
    ) -> tuple[list[dict[str, Any]], float]:
        """Retrieve top_k passages using either 'vector' or 'hybrid' (BM25 + RRF)."""
        mode_norm = mode.strip().lower()
        if mode_norm not in ("vector", "hybrid"):
            raise ValueError(f"Unsupported mode '{mode}'. Choose 'vector' or 'hybrid'.")

        self.load()
        candidate_k = max(20, top_k * 4)
        vec_hits = self._vector_search(query, n_results=candidate_k)
        max_cosine_sim = vec_hits[0]["vector_score"] if vec_hits else 0.0

        if mode_norm == "vector":
            sources = []
            for h in vec_hits[:top_k]:
                sources.append(
                    {
                        "page": h["page"],
                        "text": h["text"],
                        "score": h["vector_score"],
                        "chunk_id": h["chunk_id"],
                        "printed_page": h["printed_page"],
                        "section": h["section"],
                        "course": h["course"],
                        "vector_score": h["vector_score"],
                        "bm25_score": 0.0,
                        "vector_rank": h["vector_rank"],
                        "bm25_rank": None,
                    }
                )
            return sources, max_cosine_sim

        # Hybrid mode: Reciprocal Rank Fusion over vector + BM25 rankings.
        bm25_hits = self._bm25_search(query, n_results=candidate_k)
        fused: dict[str, dict[str, Any]] = {}

        for h in vec_hits:
            cid = h["chunk_id"]
            fused[cid] = {
                "page": h["page"],
                "text": h["text"],
                "score": 1.0 / (self.rrf_k + h["vector_rank"]),
                "chunk_id": cid,
                "printed_page": h["printed_page"],
                "section": h["section"],
                "course": h["course"],
                "vector_score": h["vector_score"],
                "bm25_score": 0.0,
                "vector_rank": h["vector_rank"],
                "bm25_rank": None,
            }

        for h in bm25_hits:
            cid = h["chunk_id"]
            rrf_add = 1.0 / (self.rrf_k + h["bm25_rank"])
            if cid in fused:
                fused[cid]["score"] += rrf_add
                fused[cid]["bm25_score"] = h["bm25_score"]
                fused[cid]["bm25_rank"] = h["bm25_rank"]
            else:
                fused[cid] = {
                    "page": h["page"],
                    "text": h["text"],
                    "score": rrf_add,
                    "chunk_id": cid,
                    "printed_page": h["printed_page"],
                    "section": h["section"],
                    "course": h["course"],
                    "vector_score": 0.0,
                    "bm25_score": h["bm25_score"],
                    "vector_rank": None,
                    "bm25_rank": h["bm25_rank"],
                }

        ranked = sorted(
            fused.values(),
            key=lambda item: (item["score"], item["vector_score"]),
            reverse=True,
        )[:top_k]

        for item in ranked:
            item["score"] = round(float(item["score"]), 4)
        return ranked, max_cosine_sim

    def _build_user_prompt(self, question: str, sources: list[dict[str, Any]]) -> str:
        blocks: list[str] = []
        for s in sources:
            meta_tag = f"chunk {s['chunk_id']}"
            if s.get("section"):
                meta_tag += f", {s['section']}"
            blocks.append(f"--- [Page {s['page']}] ({meta_tag}) ---\n{s['text']}")
        context = "\n\n".join(blocks)
        return (
            f"DOCUMENT EXCERPTS:\n\n{context}\n\n"
            f"QUESTION: {question}\n\n"
            f"Answer using ONLY the excerpts above and cite exact [Page X] numbers. "
            f"If the answer is not directly in the excerpts, reply strictly with: {REFUSAL_TEXT}"
        )

    def _generate(self, question: str, sources: list[dict[str, Any]]) -> str:
        """Call local Ollama phi4-mini deterministically with temperature=0."""
        user_prompt = self._build_user_prompt(question, sources)
        sys_prompt = (
            SYSTEM_PROMPT
            if self.collection_name == CHROMA_COLLECTION
            else build_system_prompt(self._document_name)
        )
        response = self._ollama_client.chat(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={
                "temperature": 0.0,
                "top_p": 1.0,
                "num_ctx": 4096,
                "num_predict": 512,
                "seed": 42,
            },
        )
        msg = getattr(response, "message", None)
        if msg is not None and hasattr(msg, "content"):
            return str(msg.content).strip()
        if isinstance(response, dict):
            return str(response.get("message", {}).get("content", "")).strip()
        return str(response).strip()

    def ask(
        self,
        question: str,
        mode: str = "hybrid",
        top_k: int = DEFAULT_TOP_K,
        use_guardrail: bool = True,
    ) -> dict[str, Any]:
        """Run full RAG query and return answer, sources, latency_sec, and memory_mb."""
        question = question.strip()
        if not question:
            return {
                "answer": REFUSAL_TEXT,
                "sources": [],
                "latency_sec": 0.0,
                "memory_mb": _python_rss_mb(),
                "ollama_memory_mb": _measure_ollama_rss_mb(),
                "mode": mode,
                "cited_pages": [],
                "unverified_citations": [],
                "is_refusal": True,
                "max_cosine_sim": 0.0,
                "guardrail_triggered": False,
                "retrieval_latency_sec": 0.0,
                "generation_latency_sec": 0.0,
            }

        t_start = time.perf_counter()
        with _PeakMemoryMonitor() as mem_mon:
            t_ret = time.perf_counter()
            sources, max_cosine_sim = self.retrieve(question, mode=mode, top_k=top_k)
            retrieval_sec = time.perf_counter() - t_ret

            guardrail_triggered = False
            generation_sec = 0.0

            if not sources or (use_guardrail and max_cosine_sim < self.min_cosine_sim):
                answer = REFUSAL_TEXT
                is_refusal = True
                guardrail_triggered = True
            else:
                t_gen = time.perf_counter()
                raw_answer = self._generate(question, sources)
                generation_sec = time.perf_counter() - t_gen
                answer, is_refusal = _normalize_refusal(raw_answer)

        total_sec = time.perf_counter() - t_start
        retrieved_pages = {s["page"] for s in sources}
        raw_cited = [] if is_refusal else _extract_cited_pages(answer)
        cited_pages = [p for p in raw_cited if p in retrieved_pages]
        unverified_citations = [p for p in raw_cited if p not in retrieved_pages]

        return {
            "answer": answer,
            "sources": sources,
            "latency_sec": round(total_sec, 3),
            "memory_mb": round(mem_mon.peak_python_mb, 1),
            "ollama_memory_mb": round(mem_mon.peak_ollama_mb, 1),
            "mode": mode.strip().lower(),
            "cited_pages": cited_pages,
            "unverified_citations": unverified_citations,
            "is_refusal": is_refusal,
            "max_cosine_sim": round(max_cosine_sim, 4),
            "guardrail_triggered": guardrail_triggered,
            "retrieval_latency_sec": round(retrieval_sec, 3),
            "generation_latency_sec": round(generation_sec, 3),
        }


def query_rag(
    question: str,
    mode: str = "hybrid",
    top_k: int = DEFAULT_TOP_K,
    collection_name: str = CHROMA_COLLECTION,
) -> dict[str, Any]:
    """Convenience functional wrapper supporting isolated per-PDF collections."""
    pipeline = LocalRAGPipeline(collection_name=collection_name)
    return pipeline.ask(question, mode=mode, top_k=top_k)
