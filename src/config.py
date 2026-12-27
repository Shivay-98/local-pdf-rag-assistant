"""Shared configuration and relative paths for the local RAG assistant."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

# Anchored dynamically to the repository root (zero hardcoded OS paths).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
PDF_PATH = Path(os.getenv("PDF_PATH", str(DATA_DIR / "aicte_ai_ds_curriculum.pdf")))
if not PDF_PATH.is_absolute():
    PDF_PATH = PROJECT_ROOT / PDF_PATH

INDEX_DIR = PROJECT_ROOT / "index"
CHROMA_DIR = INDEX_DIR / "chroma"
BM25_PATH = INDEX_DIR / "bm25_index.json"
MANIFEST_PATH = INDEX_DIR / "manifest.json"
BM25_DIR = INDEX_DIR / "bm25"
MANIFESTS_DIR = INDEX_DIR / "manifests"
EVAL_DIR = PROJECT_ROOT / "eval"

CHROMA_COLLECTION = "aicte_ai_ds_curriculum"
DEFAULT_DOC_LABEL = "AICTE AI&DS Curriculum (Default)"

# Strictly local models (<4B LLM only; zero cloud APIs).
LLM_MODEL = os.getenv("OLLAMA_MODEL", "phi4-mini")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

# BGE models use a query instruction prefix at retrieval time (not on passages).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Default chunking and retrieval settings.
DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 5
RRF_K = 60

# Strict refusal phrase required when the context lacks the answer.
REFUSAL_TEXT = "Not found in the provided document."

# Conservative cosine-similarity floor calibrated against real eval queries.
# Queries whose best dense similarity falls below this threshold short-circuit
# to REFUSAL_TEXT to prevent hallucination on out-of-domain questions.
MIN_COSINE_SIMILARITY = float(os.getenv("MIN_COSINE_SIMILARITY", "0.42"))


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded PDF name."""
    base = Path(filename).name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(base).stem).strip("._-")
    if not stem:
        stem = "document"
    return f"{stem[:80]}.pdf"


def make_collection_name(pdf_path: Path | str) -> str:
    """Build a deterministic, isolated, Chroma-safe collection name for a PDF."""
    path = Path(pdf_path)
    if path.exists() and PDF_PATH.exists() and path.resolve() == PDF_PATH.resolve():
        return CHROMA_COLLECTION
    slug = re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")
    if not slug:
        slug = "doc"
    slug = slug[:36].strip("_")
    short_hash = sha256_file(path)[:8] if path.exists() else hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:8]
    name = f"doc_{slug}_{short_hash}"
    # Guarantee ChromaDB naming rules (3-63 chars, starts/ends alphanumeric).
    return name[:63].strip("_")


def get_index_paths(collection_name: str) -> tuple[Path, Path]:
    """Return (bm25_json_path, manifest_json_path) isolated per collection."""
    if collection_name == CHROMA_COLLECTION:
        return BM25_PATH, MANIFEST_PATH
    return BM25_DIR / f"{collection_name}.json", MANIFESTS_DIR / f"{collection_name}.json"


def relative_display_path(path: Path) -> str:
    """Return a clean POSIX-style path relative to the project root."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name
