import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from matching.schemas import RetrievedChunk


SECTION_KEYWORDS = {
    "summary",
    "professional summary",
    "profile",
    "objective",
    "experience",
    "work experience",
    "professional experience",
    "employment",
    "internships",
    "internship",
    "projects",
    "key projects",
    "personal projects",
    "skills",
    "technical skills",
    "core competencies",
    "education",
    "certifications",
    "achievements",
    "awards",
    "publications",
    "leadership",
    "activities",
}

_MODEL_LOCK = threading.Lock()
_DENSE_MODEL_CACHE: Dict[str, Any] = {}
_DENSE_MODEL_ERRORS: Dict[str, str] = {}


class RetrieverConfig(BaseModel):
    top_k: int = Field(default=5, ge=1, le=50)
    use_dense: bool = True
    dense_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    local_files_only: bool = False
    rrf_k: int = Field(default=60, ge=1)
    enable_rerank: bool = True
    rerank_mode: Literal["lightweight", "none"] = "lightweight"
    min_chunk_chars: int = Field(default=25, ge=1)
    max_chunk_chars: int = Field(default=450, ge=100)


class RetrievalResult(BaseModel):
    chunks: List[RetrievedChunk] = Field(default_factory=list)
    mode: str = "bm25+tfidf+rrf"
    dense_used: bool = False
    fallback_used: bool = False
    fallback_reason: str = ""
    rerank_applied: bool = False
    duration_ms: float = 0.0
    total_chunks_considered: int = 0


def _tokenize_lexical(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9+#._-]+", (text or "").lower())


def _is_section_header(line: str) -> Optional[str]:
    stripped = line.strip().strip(":").strip("#").strip()
    if not stripped or len(stripped) > 50:
        return None
    lowered = stripped.lower()
    if lowered in SECTION_KEYWORDS:
        return stripped.title()
    if (
        len(stripped.split()) <= 4
        and stripped.isupper()
        and any(c.isalpha() for c in stripped)
    ):
        return stripped.title()
    if line.strip().startswith("#") and len(stripped.split()) <= 5:
        return stripped.title()
    return None


def split_resume_into_chunks(
    resume_text: str,
    min_chunk_chars: int = 25,
    max_chunk_chars: int = 450,
) -> List[Dict[str, str]]:
    """
    Splits a resume into meaningful section-aware chunks preserving chunk_id,
    section name, and original text.
    """
    cleaned = (resume_text or "").strip()
    if not cleaned:
        return []

    # Insert paragraph breaks before standalone section headers so single-newline PDFs still split cleanly
    lines_with_breaks: List[str] = []
    for raw_line in cleaned.splitlines():
        if _is_section_header(raw_line) and lines_with_breaks and lines_with_breaks[-1].strip():
            lines_with_breaks.append("")
        lines_with_breaks.append(raw_line)
    normalized = "\n".join(lines_with_breaks)

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
    current_section = "General"
    raw_blocks: List[Tuple[str, str]] = []

    for para in paragraphs:
        lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
        if not lines:
            continue

        header = _is_section_header(lines[0])
        if header and len(lines) == 1:
            current_section = header
            continue
        if header and len(lines) > 1:
            current_section = header
            body = "\n".join(lines[1:]).strip()
        else:
            body = "\n".join(lines).strip()

        if not body:
            continue

        if len(body) <= max_chunk_chars:
            raw_blocks.append((current_section, body))
        else:
            # Split oversized paragraphs along line boundaries while keeping section context
            buf: List[str] = []
            buf_len = 0
            for ln in body.splitlines():
                if buf and buf_len + len(ln) + 1 > max_chunk_chars:
                    raw_blocks.append((current_section, "\n".join(buf)))
                    buf = [ln]
                    buf_len = len(ln)
                else:
                    buf.append(ln)
                    buf_len += len(ln) + 1
            if buf:
                raw_blocks.append((current_section, "\n".join(buf)))

    # Filter tiny fragments unless doing so would discard all content
    filtered = [(sec, txt) for sec, txt in raw_blocks if len(txt.strip()) >= min_chunk_chars]
    if not filtered and raw_blocks:
        combined = "\n".join(txt for _, txt in raw_blocks).strip()
        if combined:
            filtered = [(raw_blocks[0][0], combined)]

    chunks: List[Dict[str, str]] = []
    for idx, (sec, txt) in enumerate(filtered, 1):
        chunks.append(
            {
                "chunk_id": f"chunk_{idx:03d}",
                "section": sec,
                "text": txt,
            }
        )
    return chunks


def clear_dense_model_cache() -> None:
    """Clears cached dense embedding models (primarily for testing)."""
    with _MODEL_LOCK:
        _DENSE_MODEL_CACHE.clear()
        _DENSE_MODEL_ERRORS.clear()


def get_dense_encoder(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    local_files_only: bool = False,
) -> Tuple[Optional[Any], str]:
    """
    Lazily loads and caches a SentenceTransformer model once per process so it is
    never re-downloaded on every request. Returns (model, error_message).
    """
    if os.getenv("JOBSHIELD_DISABLE_DENSE", "").strip().lower() in {"1", "true", "yes"}:
        return None, "Dense retrieval disabled via JOBSHIELD_DISABLE_DENSE."

    cache_key = f"{model_name}|local={local_files_only}"
    with _MODEL_LOCK:
        if cache_key in _DENSE_MODEL_CACHE:
            return _DENSE_MODEL_CACHE[cache_key], ""
        if cache_key in _DENSE_MODEL_ERRORS:
            return None, _DENSE_MODEL_ERRORS[cache_key]

        try:
            from sentence_transformers import SentenceTransformer

            if local_files_only:
                model = SentenceTransformer(model_name, local_files_only=True)
            else:
                try:
                    model = SentenceTransformer(model_name, local_files_only=True)
                except Exception:
                    model = SentenceTransformer(model_name)
            _DENSE_MODEL_CACHE[cache_key] = model
            return model, ""
        except Exception as exc:
            err = f"{type(exc).__name__}: {str(exc)[:180]}"
            _DENSE_MODEL_ERRORS[cache_key] = err
            return None, err


def _compute_dense_scores(
    chunk_texts: Sequence[str],
    query: str,
    encoder: Any,
) -> np.ndarray:
    embeddings = encoder.encode(
        list(chunk_texts) + [query],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    emb_arr = np.asarray(embeddings, dtype=float)
    doc_vecs = emb_arr[:-1]
    query_vec = emb_arr[-1]
    scores = np.dot(doc_vecs, query_vec)
    return np.asarray(scores, dtype=float).flatten()


def _compute_tfidf_scores(chunk_texts: Sequence[str], query: str) -> np.ndarray:
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(list(chunk_texts) + [query])
        scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()
        return np.asarray(scores, dtype=float)
    except ValueError:
        # Empty vocabulary (e.g., stopword-only input)
        return np.zeros(len(chunk_texts), dtype=float)


def _lightweight_rerank_score(
    chunk_text: str,
    section: str,
    query: str,
    rrf_score: float,
) -> float:
    """
    Lightweight deterministic reranker combining RRF score, exact term coverage,
    bigram phrase overlap, and relevant section bonus without extra model downloads.
    """
    q_tokens = [t for t in _tokenize_lexical(query) if len(t) > 2]
    c_tokens = set(_tokenize_lexical(chunk_text))
    if not q_tokens or not c_tokens:
        return rrf_score

    q_set = set(q_tokens)
    coverage = len(q_set & c_tokens) / max(len(q_set), 1)

    q_bigrams = {f"{q_tokens[i]} {q_tokens[i + 1]}" for i in range(len(q_tokens) - 1)}
    c_list = _tokenize_lexical(chunk_text)
    c_bigrams = {f"{c_list[i]} {c_list[i + 1]}" for i in range(len(c_list) - 1)}
    bigram_bonus = (
        len(q_bigrams & c_bigrams) / max(len(q_bigrams), 1) if q_bigrams else 0.0
    )

    sec_lower = section.lower()
    section_bonus = 0.01 if any(k in sec_lower for k in ("experience", "project", "skill")) else 0.0

    return round(float(rrf_score + 0.025 * coverage + 0.03 * bigram_bonus + section_bonus), 6)


def retrieve_resume_chunks(
    resume_text: str,
    query: str,
    config: Optional[RetrieverConfig] = None,
    *,
    dense_encoder_fn: Optional[Callable[[Sequence[str], str], np.ndarray]] = None,
) -> RetrievalResult:
    """
    Retrieves top-k resume chunks with metadata using BM25 + dense sentence-transformer
    embeddings (with graceful fallback to BM25 + TF-IDF cosine) combined via RRF,
    plus optional lightweight reranking.
    """
    t0 = time.perf_counter()
    cfg = config or RetrieverConfig()

    chunk_dicts = split_resume_into_chunks(
        resume_text,
        min_chunk_chars=cfg.min_chunk_chars,
        max_chunk_chars=cfg.max_chunk_chars,
    )
    total_considered = len(chunk_dicts)

    if total_considered == 0:
        return RetrievalResult(
            chunks=[],
            mode="empty",
            dense_used=False,
            fallback_used=False,
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            total_chunks_considered=0,
        )

    chunk_texts = [c["text"] for c in chunk_dicts]

    # 1. Sparse Lexical Retrieval (BM25)
    tokenized_corpus = [_tokenize_lexical(doc) for doc in chunk_texts]
    if any(tokenized_corpus):
        bm25 = BM25Okapi(tokenized_corpus)
        bm25_scores = np.asarray(bm25.get_scores(_tokenize_lexical(query)), dtype=float)
    else:
        bm25_scores = np.zeros(total_considered, dtype=float)
    bm25_ranks = np.argsort(bm25_scores)[::-1]

    # 2. Dense Retrieval (SentenceTransformer) with TF-IDF lexical fallback
    dense_scores = np.zeros(total_considered, dtype=float)
    tfidf_scores = np.zeros(total_considered, dtype=float)
    dense_used = False
    fallback_used = False
    fallback_reason = ""

    if cfg.use_dense:
        try:
            if dense_encoder_fn is not None:
                dense_scores = np.asarray(
                    dense_encoder_fn(chunk_texts, query), dtype=float
                ).flatten()
                if len(dense_scores) != total_considered:
                    raise ValueError("Custom dense encoder returned mismatched length.")
                dense_used = True
            else:
                encoder, load_err = get_dense_encoder(
                    cfg.dense_model_name, local_files_only=cfg.local_files_only
                )
                if encoder is not None:
                    dense_scores = _compute_dense_scores(chunk_texts, query, encoder)
                    dense_used = True
                else:
                    fallback_used = True
                    fallback_reason = load_err or "Dense encoder unavailable."
        except Exception as exc:
            fallback_used = True
            fallback_reason = f"{type(exc).__name__}: {str(exc)[:180]}"

    if dense_used:
        second_scores = dense_scores
        base_mode = "bm25+dense+rrf"
    else:
        tfidf_scores = _compute_tfidf_scores(chunk_texts, query)
        second_scores = tfidf_scores
        base_mode = "bm25+tfidf+rrf"

    second_ranks = np.argsort(second_scores)[::-1]

    # 3. Reciprocal Rank Fusion (RRF)
    rrf: Dict[int, float] = {}
    for rank, idx in enumerate(bm25_ranks):
        rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (cfg.rrf_k + rank)
    for rank, idx in enumerate(second_ranks):
        rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (cfg.rrf_k + rank)

    # 4. Optional lightweight reranking on candidate pool
    candidate_k = min(total_considered, max(cfg.top_k * 2, cfg.top_k))
    candidate_indices = sorted(rrf, key=rrf.get, reverse=True)[:candidate_k]

    rerank_applied = False
    rerank_scores: Dict[int, float] = {}
    if cfg.enable_rerank and cfg.rerank_mode == "lightweight" and total_considered > 1:
        rerank_applied = True
        for idx in candidate_indices:
            rerank_scores[idx] = _lightweight_rerank_score(
                chunk_texts[idx],
                chunk_dicts[idx]["section"],
                query,
                rrf[idx],
            )
        top_indices = sorted(
            candidate_indices, key=lambda i: rerank_scores[i], reverse=True
        )[: cfg.top_k]
        mode = f"{base_mode}+rerank"
    else:
        top_indices = candidate_indices[: cfg.top_k]
        mode = base_mode

    retrieved_models: List[RetrievedChunk] = []
    for idx in top_indices:
        meta = chunk_dicts[idx]
        retrieved_models.append(
            RetrievedChunk(
                chunk_id=meta["chunk_id"],
                section=meta["section"],
                text=meta["text"],
                bm25_score=round(float(bm25_scores[idx]), 4),
                dense_score=round(float(dense_scores[idx]), 4),
                tfidf_score=round(float(tfidf_scores[idx]), 4),
                rrf_score=round(float(rrf[idx]), 6),
                rerank_score=rerank_scores.get(idx),
                retrieval_method=mode,
            )
        )

    duration_ms = round((time.perf_counter() - t0) * 1000, 2)
    return RetrievalResult(
        chunks=retrieved_models,
        mode=mode,
        dense_used=dense_used,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        rerank_applied=rerank_applied,
        duration_ms=duration_ms,
        total_chunks_considered=total_considered,
    )
