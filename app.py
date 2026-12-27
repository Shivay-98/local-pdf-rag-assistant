"""Executive-ready 100% local Streamlit UI for the AICTE AI&DS Curriculum RAG assistant."""

from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path
from typing import Any

import streamlit as st

from src.config import (
    CHROMA_COLLECTION,
    DEFAULT_DOC_LABEL,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL,
    LLM_MODEL,
    MANIFESTS_DIR,
    PDF_PATH,
    REFUSAL_TEXT,
    UPLOADS_DIR,
    get_index_paths,
    make_collection_name,
    sanitize_filename,
)
from src.ingest import ingest_pdf
from src.rag import LocalRAGPipeline, check_system_readiness
from src.retrieval_utils import is_hf_model_cached, load_embedding_model

st.set_page_config(
    page_title="Local PDF RAG Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Restrained academic-editorial styling: crisp paper surface, ink hierarchy, tabular numerals,
# subtle 160ms property-scoped transitions, press feedback, and reduced-motion respect.
st.markdown(
    """
<style>
:root {
  --bg-paper: #fafaf8;
  --surface: #f2f1ec;
  --surface-card: #ffffff;
  --ink: #111827;
  --ink-muted: #4b5563;
  --border: #e4e2da;
  --accent: #1d4ed8;
  --accent-soft: #eff4ff;
  --ok: #047857;
  --ok-soft: #ecfdf5;
  --warn: #b45309;
  --warn-soft: #fffbeb;
  --ease-out: cubic-bezier(0.23, 1, 0.32, 1);
}

.block-container {
  max-width: 980px;
  padding-top: 3.25rem;
  padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
  background: rgba(250, 250, 248, 0.96);
  backdrop-filter: blur(6px);
  border-bottom: 1px solid rgba(228, 226, 218, 0.65);
}

/* Sidebar refinement */
section[data-testid="stSidebar"] {
  border-right: 1px solid var(--border);
}

.brand-eyebrow {
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-muted);
  margin-bottom: 0.3rem;
}

.app-title {
  font-size: 1.65rem;
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.2;
  color: var(--ink);
  margin: 0;
}

.app-subtitle {
  font-size: 0.92rem;
  color: var(--ink-muted);
  margin: 0.35rem 0 0 0;
  line-height: 1.45;
}

.header-row {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1rem;
  padding-bottom: 1rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 1.25rem;
  flex-wrap: wrap;
}

.mode-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.78rem;
  font-weight: 600;
  padding: 0.3rem 0.7rem;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--surface-card);
  color: var(--ink);
  font-variant-numeric: tabular-nums;
}

.mode-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--accent);
}

.status-badge {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.55rem 0.75rem;
  border-radius: 8px;
  font-size: 0.82rem;
  font-weight: 600;
  margin-bottom: 0.85rem;
  border: 1px solid transparent;
}

.status-badge.ok {
  background: var(--ok-soft);
  color: var(--ok);
  border-color: #a7f3d0;
}

.status-badge.warn {
  background: var(--warn-soft);
  color: var(--warn);
  border-color: #fde68a;
}

.status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  flex-shrink: 0;
}

.status-dot.ok { background: var(--ok); }
.status-dot.warn { background: var(--warn); }

.meta-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.82rem;
  margin: 0.4rem 0 0.9rem 0;
}

.meta-table td {
  padding: 0.32rem 0;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}

.meta-table td:first-child {
  color: var(--ink-muted);
  width: 34%;
  white-space: nowrap;
  padding-right: 0.4rem;
}

.meta-table td:last-child {
  color: var(--ink);
  font-weight: 500;
  text-align: right;
  font-variant-numeric: tabular-nums;
  overflow-wrap: normal;
  word-break: keep-all;
}

.meta-table .file-cell {
  font-size: 0.72rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}

.cite-chip {
  display: inline-block;
  font-size: 0.76rem;
  font-weight: 600;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  color: var(--accent);
  background: var(--accent-soft);
  border: 1px solid #c7d9ff;
  border-radius: 4px;
  padding: 0.02rem 0.35rem;
  margin: 0 0.08rem;
  vertical-align: baseline;
}

.refusal-box {
  background: var(--warn-soft);
  border: 1px solid #f5d380;
  border-left: 3px solid var(--warn);
  border-radius: 6px;
  padding: 0.7rem 0.9rem;
  font-size: 0.94rem;
  font-weight: 600;
  color: #78350f;
}

.metrics-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem 1.25rem;
  margin: 0.75rem 0 0.65rem 0;
  padding: 0.5rem 0.75rem;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  font-size: 0.78rem;
  color: var(--ink-muted);
  font-variant-numeric: tabular-nums;
}

.metrics-strip strong {
  color: var(--ink);
  font-weight: 600;
}

.passage-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.6rem;
  font-size: 0.75rem;
  color: var(--ink-muted);
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  margin-bottom: 0.45rem;
  padding-bottom: 0.35rem;
  border-bottom: 1px solid var(--border);
}

.passage-body {
  font-size: 0.85rem;
  line-height: 1.55;
  color: var(--ink);
  white-space: pre-wrap;
  background: var(--surface-card);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 0.7rem 0.85rem;
}

.empty-state {
  background: var(--surface-card);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1.25rem 1.4rem;
  margin-top: 0.5rem;
}

.empty-state h3 {
  font-size: 0.98rem;
  font-weight: 600;
  color: var(--ink);
  margin: 0 0 0.35rem 0;
}

.empty-state p {
  font-size: 0.86rem;
  color: var(--ink-muted);
  margin: 0;
  line-height: 1.5;
}

/* Tactile feedback on buttons without transition: all */
div[data-testid="stButton"] > button {
  transition: transform 140ms var(--ease-out), border-color 140ms ease, background-color 140ms ease;
}
div[data-testid="stButton"] > button:active {
  transform: scale(0.98);
}

@media (prefers-reduced-motion: reduce) {
  div[data-testid="stButton"] > button {
    transition: background-color 120ms ease;
  }
  div[data-testid="stButton"] > button:active {
    transform: none;
  }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_shared_embedder() -> Any:
    """Load the single local embedding model once and share it across all PDF collections."""
    local_only = is_hf_model_cached(EMBEDDING_MODEL)
    return load_embedding_model(EMBEDDING_MODEL, local_files_only=local_only)


def get_pipeline(collection_name: str) -> LocalRAGPipeline:
    """Return a cached LocalRAGPipeline bound to the selected document collection."""
    pipelines: dict[str, LocalRAGPipeline] = st.session_state.setdefault("_pipelines", {})
    if collection_name not in pipelines:
        pipe = LocalRAGPipeline(
            collection_name=collection_name,
            embedder=get_shared_embedder(),
        )
        pipe.load()
        pipelines[collection_name] = pipe
    return pipelines[collection_name]


def _discover_documents() -> list[dict[str, Any]]:
    """List the default AICTE curriculum PDF plus all uploaded/indexed PDFs in ./data/uploads/."""
    docs: list[dict[str, Any]] = []
    seen_collections: set[str] = set()

    if PDF_PATH.exists():
        _, default_manifest_path = get_index_paths(CHROMA_COLLECTION)
        manifest = {}
        if default_manifest_path.exists():
            try:
                manifest = json.loads(default_manifest_path.read_text(encoding="utf-8"))
            except Exception:
                manifest = {}
        docs.append(
            {
                "collection_name": CHROMA_COLLECTION,
                "label": DEFAULT_DOC_LABEL,
                "pdf_name": PDF_PATH.name,
                "pdf_path": PDF_PATH,
                "total_pdf_pages": manifest.get("total_pdf_pages", "—"),
                "is_default": True,
            }
        )
        seen_collections.add(CHROMA_COLLECTION)

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    for pdf_file in sorted(UPLOADS_DIR.glob("*.pdf"), key=lambda p: p.name.lower()):
        col_name = make_collection_name(pdf_file)
        if col_name in seen_collections:
            continue
        _, m_path = get_index_paths(col_name)
        total_pages: Any = "—"
        if m_path.exists():
            try:
                m_data = json.loads(m_path.read_text(encoding="utf-8"))
                total_pages = m_data.get("total_pdf_pages", "—")
            except Exception:
                pass
        docs.append(
            {
                "collection_name": col_name,
                "label": pdf_file.name,
                "pdf_name": pdf_file.name,
                "pdf_path": pdf_file,
                "total_pdf_pages": total_pages,
                "is_default": False,
            }
        )
        seen_collections.add(col_name)

    # Also surface any previously indexed upload manifests if the raw upload file is present.
    if MANIFESTS_DIR.exists():
        for m_file in sorted(MANIFESTS_DIR.glob("*.json")):
            col_name = m_file.stem
            if col_name in seen_collections:
                continue
            try:
                m_data = json.loads(m_file.read_text(encoding="utf-8"))
                docs.append(
                    {
                        "collection_name": col_name,
                        "label": m_data.get("pdf_name", col_name),
                        "pdf_name": m_data.get("pdf_name", col_name),
                        "pdf_path": UPLOADS_DIR / m_data.get("pdf_name", f"{col_name}.pdf"),
                        "total_pdf_pages": m_data.get("total_pdf_pages", "—"),
                        "is_default": False,
                    }
                )
                seen_collections.add(col_name)
            except Exception:
                continue

    return docs


def _format_answer_html(answer: str, is_refusal: bool) -> str:
    if is_refusal or answer.strip() == REFUSAL_TEXT:
        return f'<div class="refusal-box">{html.escape(REFUSAL_TEXT)}</div>'
    escaped = html.escape(answer)
    # Highlight [Page X] citation chips cleanly.
    escaped = re.sub(
        r"\[Pages?\s*([0-9,\s&and\-]+)\]",
        lambda m: f'<span class="cite-chip">Page {m.group(1).strip()}</span>',
        escaped,
        flags=re.IGNORECASE,
    )
    return escaped.replace("\n", "<br/>")


def _render_message_result(result: dict[str, Any]) -> None:
    is_refusal = bool(result.get("is_refusal"))
    st.markdown(
        _format_answer_html(result.get("answer", ""), is_refusal=is_refusal),
        unsafe_allow_html=True,
    )

    cited = result.get("cited_pages") or []
    cited_label = ", ".join(f"p. {p}" for p in cited) if cited else "None"
    mode_label = "Hybrid (BM25 + Vector)" if result.get("mode") == "hybrid" else "Vector Only"
    ollama_ram = result.get("ollama_memory_mb", 0.0)
    ollama_part = f'<span>Ollama RAM: <strong>{ollama_ram:.0f} MB</strong></span>' if ollama_ram > 0 else ""

    st.markdown(
        f"""
<div class="metrics-strip">
  <span>Latency: <strong>{result.get('latency_sec', 0.0):.2f} s</strong></span>
  <span>Python RAM: <strong>{result.get('memory_mb', 0.0):.0f} MB</strong></span>
  {ollama_part}
  <span>Mode: <strong>{html.escape(mode_label)}</strong></span>
  <span>Cited: <strong>{html.escape(cited_label)}</strong></span>
</div>
""",
        unsafe_allow_html=True,
    )

    sources = result.get("sources") or []
    if sources:
        st.caption("Retrieved source passages (click to verify exact PDF text)")
        for idx, src in enumerate(sources, start=1):
            page = src["page"]
            score = src["score"]
            score_label = "RRF" if result.get("mode") == "hybrid" else "Cosine"
            printed = src.get("printed_page")
            page_detail = f"Page {page}" + (f" · printed p. {printed}" if printed else "")
            expander_label = f"Source Passages (Page {page}) — #{idx} · {score_label} {score:.4f}"
            with st.expander(expander_label, expanded=False):
                meta_parts = [
                    f"<span>{html.escape(page_detail)}</span>",
                    f"<span>chunk: {html.escape(str(src.get('chunk_id', '')))}</span>",
                ]
                if src.get("section"):
                    meta_parts.append(f"<span>{html.escape(str(src['section']))}</span>")
                if src.get("vector_score", 0) > 0:
                    meta_parts.append(f"<span>cos: {src['vector_score']:.4f}</span>")
                if src.get("bm25_score", 0) > 0:
                    meta_parts.append(f"<span>bm25: {src['bm25_score']:.2f}</span>")
                st.markdown(
                    f'<div class="passage-meta">{"".join(meta_parts)}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="passage-body">{html.escape(src["text"])}</div>',
                    unsafe_allow_html=True,
                )


def _render_sidebar() -> tuple[str, int, bool, dict[str, Any]]:
    with st.sidebar:
        st.markdown('<div class="brand-eyebrow">On-Device RAG</div>', unsafe_allow_html=True)
        st.markdown("### Document Library")

        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        uploaded_file = st.file_uploader(
            "Upload a PDF (runs 100% locally)",
            type=["pdf"],
            help="Saved to ./data/uploads/ and indexed into its own isolated ChromaDB collection and BM25 index.",
        )

        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            upload_sig = (
                uploaded_file.name,
                hashlib.sha256(raw_bytes).hexdigest(),
            )
            if upload_sig != st.session_state.get("last_uploaded_sig"):
                safe_name = sanitize_filename(uploaded_file.name)
                dest_path = UPLOADS_DIR / safe_name
                # Avoid overwriting a different PDF with the exact same filename.
                if dest_path.exists():
                    existing_sha = hashlib.sha256(dest_path.read_bytes()).hexdigest()
                    if existing_sha != upload_sig[1]:
                        dest_path = UPLOADS_DIR / f"{dest_path.stem}_{upload_sig[1][:6]}.pdf"
                if not dest_path.exists():
                    dest_path.write_bytes(raw_bytes)

                col_name = make_collection_name(dest_path)
                with st.spinner("Indexing PDF locally..."):
                    try:
                        manifest = ingest_pdf(
                            pdf_path=dest_path,
                            collection_name=col_name,
                            offline_only=is_hf_model_cached(EMBEDDING_MODEL),
                            embedder=get_shared_embedder(),
                        )
                    except Exception as exc:
                        st.error(f"Failed to index PDF: {exc}")
                    else:
                        st.session_state["last_uploaded_sig"] = upload_sig
                        # Drop stale cached pipeline for this collection if any.
                        st.session_state.get("_pipelines", {}).pop(col_name, None)
                        st.session_state["doc_selector"] = col_name
                        if manifest.get("skipped_reindex"):
                            st.toast(f"Loaded existing index for {dest_path.name}")
                        else:
                            st.toast(
                                f"Indexed {dest_path.name} ({manifest['total_pdf_pages']} pages, "
                                f"{manifest['total_chunks']} chunks)"
                            )

        docs = _discover_documents()
        doc_by_col = {d["collection_name"]: d for d in docs}
        options = [d["collection_name"] for d in docs]

        if not options:
            st.error("No PDFs found in ./data/. Upload a PDF above to begin.")
            st.stop()

        current_selection = st.session_state.get("doc_selector")
        if current_selection not in doc_by_col:
            current_selection = options[0]
            st.session_state["doc_selector"] = current_selection

        selected_col = st.selectbox(
            "Active Document",
            options=options,
            format_func=lambda cid: doc_by_col[cid]["label"],
            key="doc_selector",
            help="Switching documents clears chat history so citations never mix across PDFs.",
        )

        # Reset conversation whenever the active document changes.
        prev_col = st.session_state.get("active_doc_collection")
        if prev_col is not None and prev_col != selected_col:
            st.session_state.messages = []
            st.toast(f"Switched to {doc_by_col[selected_col]['pdf_name']} — chat history cleared.")
        st.session_state["active_doc_collection"] = selected_col

        active_doc = doc_by_col[selected_col]
        readiness = check_system_readiness(
            collection_name=selected_col,
            pdf_path=active_doc["pdf_path"],
        )
        manifest = readiness.get("manifest") or {}
        pdf_name = manifest.get("pdf_name", active_doc["pdf_name"])
        total_pages = manifest.get("total_pdf_pages", active_doc["total_pdf_pages"])
        indexed_pages = manifest.get("indexed_pages", "—")
        total_chunks = manifest.get("total_chunks", "—")
        chunk_cfg = (
            f"{manifest.get('chunk_size')} / {manifest.get('chunk_overlap')}"
            if manifest.get("chunk_size")
            else "—"
        )

        st.caption(f"Active: **{pdf_name}** · **{total_pages}** total pages")
        st.divider()
        st.markdown("### Runtime Controls")

        offline_ready = bool(readiness["offline_ready"])
        badge_cls = "ok" if offline_ready else "warn"
        badge_text = "Offline-Ready · Zero Cloud APIs" if offline_ready else "Setup Incomplete"
        st.markdown(
            f'<div class="status-badge {badge_cls}">'
            f'<span class="status-dot {badge_cls}"></span>'
            f'<span>{html.escape(badge_text)}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

        if not offline_ready and readiness["issues"]:
            for issue in readiness["issues"]:
                st.caption(f"• {issue}")

        mode_choice = st.radio(
            "Retrieval Mode",
            options=["Hybrid", "Vector"],
            index=0,
            horizontal=True,
            help="Vector = ChromaDB dense search. Hybrid = BM25 + Vector via Reciprocal Rank Fusion.",
        )
        mode = mode_choice.lower()

        top_k = st.slider(
            "Retrieved Passages (Top-K)",
            min_value=3,
            max_value=8,
            value=DEFAULT_TOP_K,
            help="Number of page-grounded excerpts passed to phi4-mini.",
        )

        st.markdown("#### System Stack")
        st.markdown(
            f"""
<table class="meta-table">
  <tr><td>Local LLM</td><td><code>{html.escape(LLM_MODEL)}</code> (3.8B)</td></tr>
  <tr><td>Embeddings</td><td><code>{html.escape(EMBEDDING_MODEL.split('/')[-1])}</code></td></tr>
  <tr><td>Vector Store</td><td>ChromaDB (isolated)</td></tr>
  <tr><td>Lexical Index</td><td>BM25Okapi</td></tr>
  <tr><td>PDF File</td><td class="file-cell">{html.escape(str(pdf_name))}</td></tr>
  <tr><td>PDF Pages</td><td>{indexed_pages} / {total_pages} indexed</td></tr>
  <tr><td>Chunks</td><td>{total_chunks}</td></tr>
  <tr><td>Chunk / Overlap</td><td>{chunk_cfg} chars</td></tr>
</table>
""",
            unsafe_allow_html=True,
        )

        st.caption(
            "Citation numbers match 1-indexed PDF page numbers. "
            "If evidence is absent from retrieved excerpts, the assistant returns: "
            f'"{REFUSAL_TEXT}"'
        )

        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    active_info = {
        "collection_name": selected_col,
        "pdf_name": pdf_name,
        "total_pdf_pages": total_pages,
        "is_default": active_doc["is_default"],
    }
    return mode, top_k, offline_ready, active_info


def main() -> None:
    mode, top_k, offline_ready, active_doc = _render_sidebar()
    collection_name = active_doc["collection_name"]
    is_default = bool(active_doc["is_default"])
    pdf_name = str(active_doc["pdf_name"])
    total_pages = active_doc["total_pdf_pages"]

    mode_label = "Hybrid · BM25 + Vector (RRF)" if mode == "hybrid" else "Vector · Dense Baseline"
    eyebrow = (
        "AICTE 2021 Model Curriculum · B.Tech CSE (AI & DS)"
        if is_default
        else f"Uploaded PDF · {pdf_name} ({total_pages} pages)"
    )
    heading = "Local Curriculum Assistant" if is_default else "Local Document Assistant"
    subtitle = (
        "Ask questions about credits, course codes, syllabi, electives, and internships with page-level citations."
        if is_default
        else f"Ask questions strictly grounded in {pdf_name} with exact PDF page citations."
    )

    st.markdown(
        f"""
<div class="header-row">
  <div>
    <div class="brand-eyebrow">{html.escape(eyebrow)}</div>
    <h1 class="app-title">{html.escape(heading)}</h1>
    <p class="app-subtitle">{html.escape(subtitle)}</p>
  </div>
  <div class="mode-pill"><span class="mode-dot"></span><span>{html.escape(mode_label)}</span></div>
</div>
""",
        unsafe_allow_html=True,
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    empty_placeholder = st.empty()
    queued_prompt: str | None = None
    if not st.session_state.messages:
        with empty_placeholder.container():
            if is_default:
                st.markdown(
                    """
<div class="empty-state">
  <h3>Try a grounded or unanswerable query</h3>
  <p>Verify exact PDF page citations and strict refusal behavior locally using <code>phi4-mini</code>.</p>
</div>
""",
                    unsafe_allow_html=True,
                )
                st.write("")
                c1, c2, c3 = st.columns(3)
                if c1.button("Total credits?", use_container_width=True):
                    queued_prompt = "What is the total number of credits for the four-year B.Tech AI&DS program and its category-wise breakup?"
                if c2.button("PC208 details?", use_container_width=True):
                    queued_prompt = "What is the course title, semester, L-T-P, and credit count for course code PC208?"
                if c3.button("Hostel fees?", use_container_width=True):
                    queued_prompt = "What are the annual hostel fees and mess charges for first-year students?"
            else:
                st.markdown(
                    f"""
<div class="empty-state">
  <h3>Ready to query {html.escape(pdf_name)}</h3>
  <p>All answers are retrieved from this document's isolated local index (<code>{total_pages}</code> pages) with exact page citations via <code>phi4-mini</code>.</p>
</div>
""",
                    unsafe_allow_html=True,
                )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                _render_message_result(msg["result"])

    chat_hint = (
        "Ask about the AICTE AI&DS curriculum (e.g., PC305, Semester IV, internships)..."
        if is_default
        else f"Ask a question about {pdf_name}..."
    )
    user_input = st.chat_input(chat_hint)
    prompt = queued_prompt or user_input

    if prompt:
        empty_placeholder.empty()
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if not offline_ready:
                st.error(
                    "System is not offline-ready yet. Complete the setup items shown in the sidebar "
                    "(ensure Ollama is running with `phi4-mini` and run `python -m src.ingest`)."
                )
            else:
                with st.spinner(f"Retrieving ({mode}) and generating with {LLM_MODEL}..."):
                    try:
                        pipeline = get_pipeline(collection_name)
                        result = pipeline.ask(prompt, mode=mode, top_k=top_k)
                    except Exception as exc:
                        st.error(f"Local RAG error: {exc}")
                    else:
                        _render_message_result(result)
                        st.session_state.messages.append({"role": "assistant", "result": result})


if __name__ == "__main__":
    main()
