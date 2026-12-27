"""Page-by-page PDF ingestion into persistent ChromaDB and BM25 indexes.

Usage:
    python -m src.ingest
    python -m src.ingest --chunk-size 1100 --chunk-overlap 180
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Disable ChromaDB telemetry before importing chromadb.
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import chromadb
from chromadb.config import Settings
import pymupdf as fitz  # PyMuPDF

# Disable PyMuPDF's optional ONNX layout model so table extraction runs in ~7s instead of ~12m.
if hasattr(fitz, "use_layout"):
    fitz.use_layout(False)

from src.config import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    EMBEDDING_MODEL,
    INDEX_DIR,
    PDF_PATH,
    get_index_paths,
    make_collection_name,
    relative_display_path,
    sha256_file,
)
from src.retrieval_utils import load_embedding_model, normalize_text, tokenize_for_bm25

_HEADER_RE = re.compile(
    r"^\s*AICTE Model Curriculum for UG Degree Course.*$",
    re.IGNORECASE,
)
_SECTION_PATTERNS = (
    (re.compile(r"\bAPPENDIX\s*[-–]?\s*II\b.*$", re.IGNORECASE), "Appendix II: Guide to Induction Program"),
    (re.compile(r"\bAPPENDIX\s*[-–]?\s*I\b.*$", re.IGNORECASE), "Appendix I: Professional Electives"),
    (re.compile(r"\bGENERAL COURSE STRUCTURE\b", re.IGNORECASE), "General Course Structure & Theme"),
    (re.compile(r"\bSEMESTER\s*WISE\s*STRUCTURE\b", re.IGNORECASE), "Semester Wise Structure"),
    (re.compile(r"\bSEMESTER\s*[-–]?\s*(VIII|VII|VI|IV|III|II|V|I)\b", re.IGNORECASE), None),
    (re.compile(r"\bTABLE OF CONTENTS\b", re.IGNORECASE), "Table of Contents"),
    (re.compile(r"\bCOMMITTEE FOR MODEL CURRICULUM\b", re.IGNORECASE), "Committee for Model Curriculum"),
    (re.compile(r"^\s*PREFACE\s*$", re.IGNORECASE), "Preface"),
    (re.compile(r"^\s*MESSAGE\s*$", re.IGNORECASE), "Chairman's Message"),
)
_COURSE_CODE_RE = re.compile(
    r"Course\s+Code(?:\s*[|:\-]+\s*)([A-Z]{2,5}(?:\s*\([^)]+\)|\s*[-–]?\s*\d{2,3}|NNN)?)",
    re.IGNORECASE,
)
_COURSE_TITLE_RE = re.compile(r"Course\s+Title(?:\s*[|:\-]+\s*)([^|\n]+)", re.IGNORECASE)
_SEPARATOR_LINE_RE = re.compile(r"^[\*\-_=]{4,}$")


def _strip_boilerplate_lines(
    text: str,
    pdf_page: int,
    strip_aicte_boilerplate: bool = True,
) -> tuple[str, int]:
    """Optionally remove repeated AICTE running header and printed page number line."""
    if not strip_aicte_boilerplate:
        return text.strip(), 0

    printed_page = 0
    kept_lines: list[str] = []
    expected_printed = pdf_page - 1

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            if kept_lines and kept_lines[-1] != "":
                kept_lines.append("")
            continue
        if _HEADER_RE.match(line):
            continue
        if _SEPARATOR_LINE_RE.match(line):
            continue
        # Detect printed page number (usually pdf_page - 1 at top/bottom of page).
        if not printed_page and line.isdigit():
            num = int(line)
            if pdf_page > 1 and num == expected_printed:
                printed_page = num
                continue
        if pdf_page > 1 and line.isdigit() and int(line) == expected_printed and len(kept_lines) <= 2:
            printed_page = int(line)
            continue
        kept_lines.append(line)

    cleaned = "\n".join(kept_lines).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned, printed_page
def _format_table_as_markdown(table_rows: list[list[str | None]]) -> str:
    """Convert a PyMuPDF extracted table matrix into a compact Markdown table."""
    cleaned_rows: list[list[str]] = []
    for row in table_rows:
        cells = [
            re.sub(r"\s+", " ", normalize_text(str(cell or ""))).replace("|", "/")
            for cell in row
        ]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return "\n".join(" | ".join(r) for r in cleaned_rows if any(r))

    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]

    header = "| " + " | ".join(padded[0]) + " |"
    divider = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, divider, *body])


def _is_inside_any_bbox(bbox: tuple[float, float, float, float], table_bboxes: list[tuple[float, float, float, float]]) -> bool:
    """Return True if a text block center sits inside any extracted table bbox."""
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    for tx0, ty0, tx1, ty1 in table_bboxes:
        if (tx0 - 3) <= cx <= (tx1 + 3) and (ty0 - 3) <= cy <= (ty1 + 3):
            return True
    return False


def _detect_section(text: str, current_section: str) -> str:
    """Infer section title from heading text while carrying state across pages."""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    head_sample = "\n".join(lines[:6])
    # Keep "Semester Wise Structure" active across the compact overview tables (no Course Code lines).
    if current_section == "Semester Wise Structure" and "course code :" not in text.lower() and "course code:" not in text.lower():
        if re.search(r"^\s*SEMESTER\s*[-–]\s*I\s*$", head_sample, re.IGNORECASE | re.MULTILINE):
            return "Semester I"
        return current_section
    for pattern, fixed_label in _SECTION_PATTERNS:
        match = pattern.search(head_sample)
        if not match:
            continue
        if fixed_label is not None:
            return fixed_label
        roman = match.group(1).upper()
        # Only update semester when it looks like a standalone heading, not body prose.
        if re.search(rf"^\s*SEMESTER\s*[-–]?\s*{roman}\s*$", head_sample, re.IGNORECASE | re.MULTILINE):
            return f"Semester {roman}"
    return current_section


def _extract_course_from_text(text: str) -> str | None:
    """Return 'CODE: Title' if a Course Code + Course Title header appears inside text."""
    code_match = _COURSE_CODE_RE.search(text)
    title_match = _COURSE_TITLE_RE.search(text)
    if code_match and title_match:
        code = re.sub(r"\s+", " ", code_match.group(1)).strip(" :-")
        title = re.sub(r"\s+", " ", title_match.group(1)).strip(" :-")
        if len(title) > 85:
            title = title[:82].rstrip() + "..."
        return f"{code}: {title}"
    return None


def _is_semester_overview_or_divider(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 40 and re.search(r"^\s*SEMESTER\s*[-–]?\s*(I|II|III|IV|V|VI|VII|VIII)\s*$", stripped, re.IGNORECASE):
        return True
    return False


def _line_text_from_dict_line(line: dict[str, Any]) -> str:
    """Reconstruct readable text from a PyMuPDF dict line."""
    return "".join(span.get("text", "") for span in line.get("spans", []))


def _extract_non_table_lines(
    page: Any,
    table_bboxes: list[tuple[float, float, float, float]],
) -> list[tuple[float, str]]:
    """Extract text at line granularity outside table bboxes, preserving paragraph breaks."""
    raw = page.get_text("dict")
    items: list[tuple[float, str]] = []

    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        kept_lines: list[tuple[float, str]] = []
        for line in block.get("lines", []):
            bbox = tuple(line["bbox"])
            if table_bboxes and _is_inside_any_bbox(bbox, table_bboxes):
                continue
            txt = normalize_text(_line_text_from_dict_line(line))
            if txt:
                kept_lines.append((bbox[1], txt))

        if not kept_lines:
            continue

        # Rebuild using exact line y-tracking so multi-line paragraphs stay together cleanly.
        para_groups: list[tuple[float, float, list[str]]] = [
            (kept_lines[0][0], kept_lines[0][0], [kept_lines[0][1]])
        ]
        for y0, txt in kept_lines[1:]:
            start_y, last_y, texts = para_groups[-1]
            if y0 - last_y > 26:
                para_groups.append((y0, y0, [txt]))
            else:
                texts.append(txt)
                para_groups[-1] = (start_y, y0, texts)

        for start_y, _last_y, texts in para_groups:
            joined = normalize_text("\n".join(texts))
            if joined:
                items.append((start_y, joined))

    return items


def extract_pages(
    pdf_path: Path,
    is_curriculum_doc: bool = True,
) -> tuple[list[dict[str, Any]], int, int]:
    """Parse PDF page-by-page preserving table rows and exact page metadata.

    Returns:
        (pages, total_pdf_pages, total_tables_extracted)
    """
    doc = fitz.open(str(pdf_path))
    total_pages = len(doc)
    extracted_pages: list[dict[str, Any]] = []
    total_tables = 0
    current_section = "Cover" if is_curriculum_doc else ""

    try:
        for page_idx in range(total_pages):
            pdf_page = page_idx + 1
            page = doc[page_idx]

            items: list[tuple[float, str]] = []
            table_bboxes: list[tuple[float, float, float, float]] = []

            # Only scan pages that actually contain vector drawing primitives (tables/grids).
            tables = []
            if len(page.get_drawings()) >= 8:
                try:
                    finder = page.find_tables()
                    tables = list(finder.tables) if finder and finder.tables else []
                except Exception:
                    tables = []

            for table in tables:
                rows = table.extract()
                if not rows or len(rows) < 2:
                    continue
                col_count = max(len(r) for r in rows)
                if col_count < 2:
                    continue
                non_empty_cells = sum(
                    1 for r in rows for c in r if c and str(c).strip()
                )
                if non_empty_cells < 4:
                    continue
                md = _format_table_as_markdown(rows)
                if not md.strip():
                    continue
                bbox = tuple(table.bbox)
                table_bboxes.append(bbox)
                items.append((bbox[1], md))
                total_tables += 1

            # Extract non-table text at line granularity so lines adjacent to tables are never dropped.
            items.extend(_extract_non_table_lines(page, table_bboxes))
            items.sort(key=lambda pair: pair[0])

            combined_raw = "\n\n".join(text for _, text in items)
            cleaned, printed_page = _strip_boilerplate_lines(
                combined_raw,
                pdf_page,
                strip_aicte_boilerplate=is_curriculum_doc,
            )

            # Update section BEFORE skipping short divider pages like "SEMESTER - I" (12 chars).
            if is_curriculum_doc:
                if pdf_page == 1:
                    current_section = "Cover"
                elif cleaned:
                    current_section = _detect_section(cleaned, current_section)

            # Skip blank / running-header-only / title-only divider pages.
            if len(cleaned) < 15:
                continue

            extracted_pages.append(
                {
                    "page_number": pdf_page,
                    "printed_page": printed_page or (pdf_page - 1 if (is_curriculum_doc and pdf_page > 1) else 0),
                    "section": current_section,
                    "text": cleaned,
                }
            )
    finally:
        doc.close()

    return extracted_pages, total_pages, total_tables


def _split_oversized_unit(unit: str, chunk_size: int) -> list[str]:
    """Split a single paragraph/unit longer than chunk_size on sentences or whitespace."""
    if len(unit) <= chunk_size:
        return [unit]

    # Prefer single-newline breaks (keeps table rows intact!).
    lines = [ln for ln in unit.split("\n") if ln.strip()]
    if len(lines) > 1:
        pieces: list[str] = []
        buf = ""
        for line in lines:
            if len(line) > chunk_size:
                if buf:
                    pieces.append(buf)
                    buf = ""
                pieces.extend(_split_by_sentences_or_words(line, chunk_size))
                continue
            candidate = f"{buf}\n{line}" if buf else line
            if len(candidate) <= chunk_size:
                buf = candidate
            else:
                if buf:
                    pieces.append(buf)
                buf = line
        if buf:
            pieces.append(buf)
        return pieces

    return _split_by_sentences_or_words(unit, chunk_size)


def _split_by_sentences_or_words(text: str, chunk_size: int) -> list[str]:
    """Split text at sentence boundaries, falling back to word boundaries."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    pieces: list[str] = []
    buf = ""
    for sent in sentences:
        if len(sent) > chunk_size:
            if buf:
                pieces.append(buf)
                buf = ""
            words = sent.split()
            word_buf = ""
            for word in words:
                candidate = f"{word_buf} {word}" if word_buf else word
                if len(candidate) <= chunk_size:
                    word_buf = candidate
                else:
                    if word_buf:
                        pieces.append(word_buf)
                    word_buf = word
            if word_buf:
                buf = word_buf
            continue

        candidate = f"{buf} {sent}" if buf else sent
        if len(candidate) <= chunk_size:
            buf = candidate
        else:
            if buf:
                pieces.append(buf)
            buf = sent

    if buf:
        pieces.append(buf)
    return pieces


def _tail_overlap(text: str, overlap: int) -> str:
    """Take up to `overlap` trailing characters without splitting a Markdown table header."""
    if overlap <= 0 or len(text) <= overlap:
        return text.strip()
    snippet = text[-overlap:]
    # Prefer cutting at a newline inside the overlap window (keeps table rows whole).
    nl_pos = snippet.find("\n")
    if 0 <= nl_pos < len(snippet) // 2:
        candidate = snippet[nl_pos + 1 :].strip()
    else:
        space_pos = snippet.find(" ")
        candidate = snippet[space_pos + 1 :].strip() if 0 <= space_pos < len(snippet) // 2 else snippet.strip()

    # If overlap starts on a Markdown divider row "| --- |", pull in the header row directly above it.
    if candidate.startswith("| ---") or candidate.startswith("|---"):
        full_lines = text.split("\n")
        first_line = candidate.split("\n", 1)[0].strip()
        for idx, line in enumerate(full_lines):
            if line.strip() == first_line and idx > 0:
                candidate = "\n".join(full_lines[idx - 1 :]).strip()
                break
    return candidate


def chunk_page_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Chunk one page's text cleanly without crossing page boundaries."""
    if not text.strip():
        return []
    if len(text) <= chunk_size:
        return [text.strip()]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        units.extend(_split_oversized_unit(para, chunk_size))

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
            continue
        candidate = f"{current}\n\n{unit}"
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current.strip())
            overlap_prefix = _tail_overlap(current, chunk_overlap)
            # Keep overlap only if combining still fits comfortably in chunk_size.
            if overlap_prefix and len(overlap_prefix) + 2 + len(unit) <= chunk_size:
                current = f"{overlap_prefix}\n\n{unit}"
            else:
                current = unit

    if current.strip():
        chunks.append(current.strip())
    return chunks


def _build_contextual_text(chunk_text: str, section: str, course: str) -> str:
    """Create contextual string for embeddings/BM25 WITHOUT altering stored passage text."""
    header_parts: list[str] = []
    if section and section not in ("Cover",):
        header_parts.append(section)
    if course and course.split(":")[0].lower() not in chunk_text.lower()[:120]:
        header_parts.append(course)
    if not header_parts:
        return chunk_text
    return f"[{' | '.join(header_parts)}]\n{chunk_text}"


def _try_load_existing_manifest(
    collection_name: str,
    pdf_sha: str,
    bm25_path: Path,
    manifest_path: Path,
) -> dict[str, Any] | None:
    """Return existing manifest if isolated ChromaDB collection + BM25 index already exist."""
    if not (CHROMA_DIR.exists() and bm25_path.exists() and manifest_path.exists()):
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("pdf_sha256") != pdf_sha:
            return None
        client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        col = client.get_collection(name=collection_name)
        if col.count() > 0:
            manifest["skipped_reindex"] = True
            return manifest
    except Exception:
        return None
    return None


def ingest_pdf(
    pdf_path: str | Path,
    collection_name: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_model_name: str = EMBEDDING_MODEL,
    offline_only: bool = False,
    force: bool = False,
    embedder: Any = None,
) -> dict[str, Any]:
    """Parse a PDF into an isolated ChromaDB collection and BM25 index.

    If a matching index for (pdf_path, collection_name) already exists on disk
    and ``force`` is False, returns the existing manifest immediately without re-embedding.
    """
    resolved_pdf = Path(pdf_path)
    if not resolved_pdf.is_absolute():
        resolved_pdf = Path.cwd() / resolved_pdf
    if not resolved_pdf.exists():
        raise FileNotFoundError(
            f"PDF not found at {resolved_pdf}. Place the PDF in ./data/ or upload via the sidebar."
        )
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    target_collection = collection_name or make_collection_name(resolved_pdf)
    bm25_path, manifest_path = get_index_paths(target_collection)
    pdf_sha = sha256_file(resolved_pdf)

    if not force:
        existing = _try_load_existing_manifest(target_collection, pdf_sha, bm25_path, manifest_path)
        if existing is not None:
            print(
                f"[ingest] Reusing existing index for '{target_collection}' "
                f"({existing.get('total_chunks')} chunks, {existing.get('total_pdf_pages')} pages)."
            )
            return existing

    is_curriculum_doc = target_collection == CHROMA_COLLECTION
    t0 = time.perf_counter()
    print(f"[ingest] Parsing PDF ({target_collection}): {relative_display_path(resolved_pdf)}")
    pages, total_pdf_pages, total_tables = extract_pages(
        resolved_pdf,
        is_curriculum_doc=is_curriculum_doc,
    )
    if not pages:
        raise ValueError(
            "No extractable text found in this PDF (it may be scanned or image-only). "
            "Please upload a text-based PDF."
        )
    print(
        f"[ingest] Extracted {len(pages)}/{total_pdf_pages} non-blank pages "
        f"({total_tables} structured tables detected)."
    )

    records: list[dict[str, Any]] = []
    source_name = resolved_pdf.name
    running_section = ""
    running_course = ""
    for page_info in pages:
        pdf_page = page_info["page_number"]
        printed_page = page_info["printed_page"]
        section = page_info["section"]
        if section != running_section:
            running_section = section
            running_course = ""
        page_chunks = chunk_page_text(page_info["text"], chunk_size, chunk_overlap)

        for idx, chunk_text in enumerate(page_chunks):
            chunk_id = f"p{pdf_page:03d}_c{idx:02d}"
            if is_curriculum_doc:
                # Update running course strictly sequentially chunk-by-chunk to prevent bleed onto prior course tail.
                if _is_semester_overview_or_divider(chunk_text):
                    running_course = ""
                elif section.startswith("Semester ") and section != "Semester Wise Structure" or section.startswith("Appendix I"):
                    found_course = _extract_course_from_text(chunk_text)
                    if found_course:
                        running_course = found_course
                else:
                    running_course = ""
            else:
                running_course = ""

            contextual = _build_contextual_text(chunk_text, section, running_course)
            records.append(
                {
                    "chunk_id": chunk_id,
                    "page_number": pdf_page,
                    "printed_page": printed_page,
                    "section": section,
                    "course": running_course,
                    "source": source_name,
                    "text": chunk_text,
                    "contextual_text": contextual,
                }
            )

    if not records:
        raise ValueError("PDF produced zero text chunks after extraction.")

    print(
        f"[ingest] Created {len(records)} page-aligned chunks "
        f"(chunk_size={chunk_size}, chunk_overlap={chunk_overlap})."
    )

    if embedder is None:
        print(f"[ingest] Loading local embedding model: {embedding_model_name}")
        embedder = load_embedding_model(embedding_model_name, local_files_only=offline_only)

    contextual_texts = [r["contextual_text"] for r in records]
    embeddings = embedder.encode(
        contextual_texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    embeddings_list = embeddings.tolist()

    # Persist isolated ChromaDB collection cleanly.
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    try:
        client.delete_collection(name=target_collection)
    except Exception:
        pass

    collection = client.create_collection(
        name=target_collection,
        metadata={"hnsw:space": "cosine", "embedding_model": embedding_model_name},
    )

    ids = [r["chunk_id"] for r in records]
    documents = [r["text"] for r in records]  # exact extracted PDF passage text
    metadatas = [
        {
            "chunk_id": r["chunk_id"],
            "page_number": r["page_number"],
            "printed_page": r["printed_page"],
            "section": r["section"],
            "course": r["course"],
            "source": r["source"],
        }
        for r in records
    ]

    batch_size = 128
    for start in range(0, len(records), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            embeddings=embeddings_list[start:end],
            metadatas=metadatas[start:end],
        )

    # Persist isolated BM25 corpus & pre-tokenized terms as safe JSON.
    bm25_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    bm25_payload = {
        "collection_name": target_collection,
        "embedding_model": embedding_model_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "chunks": [
            {
                "chunk_id": r["chunk_id"],
                "page_number": r["page_number"],
                "printed_page": r["printed_page"],
                "section": r["section"],
                "course": r["course"],
                "source": r["source"],
                "text": r["text"],
                "tokens": tokenize_for_bm25(r["contextual_text"]),
            }
            for r in records
        ],
    }
    bm25_path.write_text(json.dumps(bm25_payload, ensure_ascii=False), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 2)
    manifest = {
        "pdf_name": source_name,
        "pdf_relative_path": relative_display_path(resolved_pdf),
        "pdf_sha256": pdf_sha,
        "total_pdf_pages": total_pdf_pages,
        "indexed_pages": len(pages),
        "skipped_blank_pages": total_pdf_pages - len(pages),
        "tables_extracted": total_tables,
        "total_chunks": len(records),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_model": embedding_model_name,
        "chroma_collection": target_collection,
        "chroma_dir": relative_display_path(CHROMA_DIR),
        "bm25_path": relative_display_path(bm25_path),
        "ingest_seconds": elapsed,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "skipped_reindex": False,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"[ingest] Done in {elapsed:.2f}s -> ChromaDB[{target_collection}] "
        f"({relative_display_path(CHROMA_DIR)}), BM25 ({relative_display_path(bm25_path)})."
    )
    return manifest


def build_indexes(
    pdf_path: Path = PDF_PATH,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_model_name: str = EMBEDDING_MODEL,
    offline_only: bool = False,
    force: bool = True,
) -> dict[str, Any]:
    """Backward-compatible wrapper for CLI ingestion of the default curriculum PDF."""
    collection = make_collection_name(pdf_path)
    return ingest_pdf(
        pdf_path=pdf_path,
        collection_name=collection,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_model_name=embedding_model_name,
        offline_only=offline_only,
        force=force,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest AICTE AI&DS curriculum PDF into local ChromaDB + BM25 indexes."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=PDF_PATH,
        help="Path to curriculum PDF (default: ./data/aicte_ai_ds_curriculum.pdf).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Maximum characters per chunk (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Character overlap between consecutive chunks on the same page (default: {DEFAULT_CHUNK_OVERLAP}).",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=EMBEDDING_MODEL,
        help=f"Sentence-Transformers model name (default: {EMBEDDING_MODEL}).",
    )
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="Require embedding model weights to be present locally without network access.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    pdf_arg = args.pdf if args.pdf.is_absolute() else Path.cwd() / args.pdf
    build_indexes(
        pdf_path=pdf_arg,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        embedding_model_name=args.embedding_model,
        offline_only=args.offline_only,
    )
