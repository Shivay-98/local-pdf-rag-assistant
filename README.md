# Local On-Device AICTE AI&DS Curriculum RAG Assistant

A 100% local, zero-cloud-API Retrieval-Augmented Generation (RAG) assistant for querying the 157-page **AICTE 2021 Model Curriculum for B.Tech CSE (Artificial Intelligence & Data Science)** (`data/aicte_ai_ds_curriculum.pdf`) on a standard laptop. It parses the PDF page-by-page with PyMuPDF (`fitz`) including structured credit/semester tables, indexes page-aligned chunks into persistent local **ChromaDB** (with `BAAI/bge-small-en-v1.5` embeddings) and **BM25Okapi**, supports live switching between **Vector baseline** and **Hybrid (BM25 + Vector via Reciprocal Rank Fusion)** retrieval, generates grounded answers exclusively through local **Ollama `phi4-mini` (3.8B)** with exact `[Page X]` citations, and strictly refuses out-of-scope questions with `"Not found in the provided document."`

## Architecture

```mermaid
flowchart LR
    PDF["data/aicte_ai_ds_curriculum.pdf<br/>(157 pages)"] --> Ingest["src/ingest.py<br/>PyMuPDF + table extraction<br/>page-aligned chunking"]
    Ingest --> Chroma["index/chroma<br/>ChromaDB (cosine)<br/>BAAI/bge-small-en-v1.5"]
    Ingest --> BM25["index/bm25_index.json<br/>BM25Okapi tokens"]

    User["User Question"] --> RAG["src/rag.py<br/>LocalRAGPipeline"]
    Chroma --> Retriever{"Mode Toggle"}
    BM25 --> Retriever
    Retriever -- "vector" --> TopK["Top-K Source Passages<br/>(page_number, chunk_id, score)"]
    Retriever -- "hybrid (RRF, k=60)" --> TopK

    TopK --> Guard{"Cosine Guardrail<br/>+ Grounded Prompt"}
    Guard -- "pass" --> LLM["Ollama (local HTTP)<br/>phi4-mini (3.8B, temp=0)"]
    Guard -- "below floor" --> Refuse["Not found in the<br/>provided document."]
    LLM --> Verify["Citation Verifier<br/>[Page X] + refusal normalizer"]
    Verify --> UI["app.py (Streamlit)<br/>Answer + Metrics + Source Cards"]
    Refuse --> UI
```

## Setup (< 10 Minutes)

### Prerequisites
- Python **3.11** (recommended; matches all pinned wheels)
- [Ollama](https://ollama.com/download) installed locally

### 1. Pull the local `<4B` model (one-time download, ~2.5 GB)

```bash
ollama pull phi4-mini
```

*(Windows note: if `ollama` is not on your `PATH`, use `& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull phi4-mini`. The Python app talks to `http://127.0.0.1:11434` directly and works even when `ollama.exe` is off-PATH.)*

### 2. Create a virtual environment and install pinned dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Build the local ChromaDB & BM25 indexes

```bash
python -m src.ingest
```

Configurable flags: `--chunk-size 900 --chunk-overlap 150 --embedding-model BAAI/bge-small-en-v1.5 --offline-only`.  
*(First run caches `BAAI/bge-small-en-v1.5` (~133 MB) locally. After that, all queries execute with `HF_HUB_OFFLINE=1` and `local_files_only=True`.)*

### 4. Launch the Streamlit UI

```bash
streamlit run app.py
```

The sidebar includes:
- **Document Library:** Upload any text-based PDF locally (`st.file_uploader`, saved to `./data/uploads/`, gitignored) and switch between the default AICTE curriculum and uploaded PDFs via the `Active Document` dropdown. Each PDF gets its own isolated ChromaDB collection and BM25 index (reused immediately if already indexed), and switching clears chat history so citations never mix across documents.
- **Runtime Controls:** Live **Offline-Ready** indicator verifying the active PDF, isolated ChromaDB collection, BM25 index, cached embedding model, and reachable local `phi4-mini` instance. Streamlit telemetry is disabled via `.streamlit/config.toml` (`gatherUsageStats = false`).

### 5. Run the 25-question evaluation (Vector vs Hybrid)

```bash
python -m eval.run_eval
```

Exports:
- `eval/results_vector.csv`
- `eval/results_hybrid.csv`
- `eval/comparison.md`

## Project Structure

```text
.
├── data/
│   └── aicte_ai_ds_curriculum.pdf
├── src/
│   ├── config.py             # Shared relative paths & offline model defaults
│   ├── retrieval_utils.py    # Normalization, BM25 tokenizer, offline HF loader
│   ├── ingest.py             # Page-by-page PyMuPDF + table extraction -> ChromaDB + BM25
│   └── rag.py                # Vector & Hybrid (RRF) pipeline, guardrail, psutil telemetry
├── eval/
│   ├── questions.json        # 25 grounded tests (10 easy, 10 hard, 5 unanswerable)
│   └── run_eval.py           # Automated Vector vs Hybrid evaluator & CSV/MD exporter
├── app.py                    # Streamlit UI with citations, latency, RAM, & Offline-Ready badge
├── requirements.txt          # Pinned dependencies
└── .streamlit/config.toml    # Telemetry disabled + light academic theme
```

## Evaluation Results (Before vs After)

Measured locally on this laptop with `eval/run_eval.py` (`phi4-mini`, `temperature=0.0`, `seed=42`, `top_k=5`, 25 questions: 10 Easy, 10 Hard, 5 Unanswerable; total runtime `1189.9 s`). Full per-question logs are exported in [eval/results_vector.csv](eval/results_vector.csv), [eval/results_hybrid.csv](eval/results_hybrid.csv), and [eval/comparison.md](eval/comparison.md).

| Metric | Vector (Baseline) | Hybrid (BM25 + RRF) | Delta |
| --- | ---: | ---: | ---: |
| Retrieval Hit@5 — All Answerable (20) | 90.0% | **100.0%** | **+10.0%** |
| Retrieval Hit@5 — Easy (10) | 90.0% | **100.0%** | **+10.0%** |
| Retrieval Hit@5 — Hard (10) | 90.0% | **100.0%** | **+10.0%** |
| Multi-Page Recall@5 — All Answerable | 76.9% | **86.1%** | **+9.2%** |
| Multi-Page Recall@5 — Hard (10) | 78.8% | **80.5%** | **+1.7%** |
| Verified Citation Accuracy — Answerable (20) | 60.0% | **75.0%** | **+15.0%** |
| Verified Citation Accuracy — Easy (10) | 40.0% | **60.0%** | **+20.0%** |
| Verified Citation Accuracy — Hard (10) | 80.0% | **90.0%** | **+10.0%** |
| Key-Term Coverage (proxy) — Answerable | 60.0% | **70.8%** | **+10.8%** |
| Key-Term Coverage (proxy) — Hard (10) | 60.0% | **61.7%** | **+1.7%** |
| Strict Refusal Accuracy — Unanswerable (5) | **100.0%** | **100.0%** | 0.0% |
| False Refusals on Answerable (lower is better) | 5 | **3** | **-2** |
| Questions w/ Unverified Citations | **0** | **0** | 0 |
| Avg Latency (s) | 26.34 s | 21.25 s | -5.09 s* |
| P95 Latency (s) | 44.20 s | 37.61 s | -6.59 s* |
| Peak Python RAM (MB) | 649.0 MB | 207.8 MB | -441.2 MB* |
| Peak Ollama + `llama-server` RAM (MB) | 5646.1 MB | 4663.4 MB | -982.7 MB* |

> \* **Measurement note:** `Vector` ran first (fresh warmup) and `Hybrid` ran second in the same process. The lower Python/Ollama RSS and latency in the second pass reflect OS memory paging/working-set trimming and shorter refusals/model warmth — not lower algorithmic cost of RRF. `ollama_memory_mb` sums `ollama*` plus recursive child runner processes (`llama-server.exe`), so the ~4.6–5.6 GB figure reflects the true total RAM footprint of `phi4-mini` + KV cache. *Key-Term Coverage* is a deterministic lexical proxy, not an LLM judge.

### 3 Worst Failures (Hybrid Mode — Verified Root Causes)

1. **`E05` (Easy — Over-conservative 3.8B refusal despite exact Rank #1 hit):** Asking for the three Audit Courses (`AU101`, `AU202`, `AU301`), semesters, and credits retrieved `p020_c00` at Rank #1 containing the **entire** Audit Courses table verbatim, yet `phi4-mini` still emitted `"Not found in the provided document."` **Fix:** reduce distractor chunks (e.g., `top_k=3–4` or reranking) and add one concise Markdown-table few-shot example to the prompt.
2. **`H09` (Hard — Multi-hop retrieval miss):** Asking for both the top 3 SIP module hours (PDF p. 151) *and* mentor/buddy ratios (PDF pp. 152–153) retrieved `152, 153, 147, 147, 154` — missing page `151`. `phi4-mini` refused rather than inventing hours. **Fix:** increase `top_k` or add lightweight sub-query decomposition / cross-encoder reranking for multi-part questions.
3. **`E10` (Easy — Heading-detached table chunk):** Asking for Semester III total credits and weekly hours retrieved `p025_c02`, which contains the full Semester III course rows and `| TOTAL | 31 | 23 | 1 | 7 | 27.5 |` row — **but the `SEMESTER III` heading stayed at the bottom of `p025_c01`**, so `phi4-mini` could not prove which semester the table belonged to and refused. **Fix:** attach the nearest preceding heading (`SEMESTER III`) to every Markdown table chunk during `src/ingest.py`.

*(Additional observed issues in CSV logs: `E01` and `E02` produced exact answers — `163` and `PC304 / Sem VI / 3-0-2 / 4 credits` — but omitted the inline `[Page X]` tag; `H05` missed page `130` and attributed NLP textbooks to Speech Processing; `H08` misread Semester VII's `18` credits as Semester VIII's `16`.)*

### Observed Build / Run Notes
- `pymupdf.use_layout(False)` cuts table extraction from ~12 minutes (ONNX layout model) to ~7 seconds across all 157 pages while extracting 113 structured Markdown tables.
- Cold `src/ingest.py` took `455.84 s` (including first-time `BAAI/bge-small-en-v1.5` download); offline re-ingest (`--offline-only`) took `308.52 s` on CPU for 401 chunks.
