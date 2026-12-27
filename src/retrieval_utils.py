"""Shared text normalization, tokenization, and offline-safe embedding helpers."""

from __future__ import annotations

import os
import re
from typing import Iterable

from huggingface_hub import try_to_load_from_cache

from src.config import BGE_QUERY_PREFIX

# Conservative English stopword set for BM25 so technical terms and course codes dominate.
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "did", "do", "does", "for", "from", "had", "has", "have", "how",
        "in", "into", "is", "it", "its", "may", "might", "more", "most", "no",
        "not", "of", "on", "or", "our", "out", "over", "shall", "should", "so",
        "some", "such", "than", "that", "the", "their", "them", "then", "there",
        "these", "they", "this", "those", "to", "under", "up", "was", "were",
        "what", "when", "where", "which", "who", "whom", "why", "will", "with",
        "would", "you", "your",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def normalize_text(text: str) -> str:
    """Clean PDF extraction artifacts while preserving course codes and table pipes."""
    if not text:
        return ""
    replacements = {
        "\u00a0": " ",   # non-breaking space
        "\u00ad": "",    # soft hyphen
        "\u200b": "",    # zero-width space
        "\ufeff": "",    # BOM
        "\u2010": "-",   # hyphen
        "\u2011": "-",   # non-breaking hyphen
        "\u2012": "-",   # figure dash
        "\u2013": "-",   # en dash
        "\u2014": "-",   # em dash
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "- ",  # bullet
        "\u25cf": "- ",  # black circle bullet
        "\u25aa": "- ",  # square bullet
        "\uf0b7": "- ",  # Private Use Area bullet
        "\uf0d8": "- ",  # Private Use Area arrow bullet
        "\ufffd": " ",   # replacement glyph found in source PDF line breaks
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin lowercase line-break hyphenations (e.g., "non-\ndeterministic" -> "non-deterministic"
    # kept as hyphenated when lowercase-lowercase compound looks intentional, or rejoined cleanly).
    text = re.sub(r"([a-z]{2,})-\n([a-z]{2,})", r"\1\2", text)
    # Collapse excessive horizontal whitespace per line while keeping newlines intact.
    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text for BM25 while preserving course codes like PC208, HS102, H-102."""
    tokens: list[str] = []
    for match in _TOKEN_RE.findall(text.lower()):
        if "-" in match:
            parts = match.split("-")
            compact = "".join(parts)
            # Keep original hyphenated token, compact form (e.g. h102), and meaningful subparts.
            if match not in _STOPWORDS:
                tokens.append(match)
            if len(compact) >= 2 and compact != match:
                tokens.append(compact)
            for part in parts:
                if part and part not in _STOPWORDS:
                    tokens.append(part)
        else:
            if match not in _STOPWORDS and (len(match) > 1 or match.isdigit()):
                tokens.append(match)
    return tokens


def format_query_for_embedding(query: str, model_name: str) -> str:
    """Apply BGE query instruction prefix when using a BGE embedding model."""
    query = query.strip()
    if "bge-" in model_name.lower() and not query.startswith(BGE_QUERY_PREFIX):
        return f"{BGE_QUERY_PREFIX}{query}"
    return query


def is_hf_model_cached(model_name: str) -> bool:
    """Check whether key model weights exist in the local Hugging Face cache."""
    for candidate in ("config.json", "modules.json", "model.safetensors", "pytorch_model.bin"):
        try:
            result = try_to_load_from_cache(repo_id=model_name, filename=candidate)
        except Exception:
            continue
        if isinstance(result, str) and os.path.exists(result):
            return True
    return False


def load_embedding_model(model_name: str, local_files_only: bool = False):
    """Load SentenceTransformer model locally (strictly offline when requested)."""
    if local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        model_name,
        device="cpu",
        local_files_only=local_files_only,
    )


def deduplicate_preserve_order(items: Iterable[int]) -> list[int]:
    """Return unique integers preserving first-seen order."""
    seen: set[int] = set()
    out: list[int] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
