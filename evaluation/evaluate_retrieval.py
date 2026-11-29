import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Set

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from evaluation.metrics import (
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    safe_mean,
)
from matching.retriever import (
    RetrieverConfig,
    _tokenize_lexical,
    retrieve_resume_chunks,
    split_resume_into_chunks,
)


DEFAULT_BENCHMARK_PATH = Path(__file__).parent / "dataset" / "benchmark.json"


def load_benchmark_cases(path: Path = DEFAULT_BENCHMARK_PATH) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload.get("cases", [])


def _bm25_only_retrieve(resume_text: str, query: str, top_k: int) -> List[str]:
    chunks = split_resume_into_chunks(resume_text)
    if not chunks:
        return []
    texts = [c["text"] for c in chunks]
    bm25 = BM25Okapi([_tokenize_lexical(t) for t in texts])
    scores = bm25.get_scores(_tokenize_lexical(query))
    idx = np.argsort(scores)[::-1][:top_k]
    return [texts[int(i)] for i in idx]


def _tfidf_only_retrieve(resume_text: str, query: str, top_k: int) -> List[str]:
    chunks = split_resume_into_chunks(resume_text)
    if not chunks:
        return []
    texts = [c["text"] for c in chunks]
    try:
        vec = TfidfVectorizer(stop_words="english")
        mat = vec.fit_transform(texts + [query])
        scores = cosine_similarity(mat[-1], mat[:-1]).flatten()
    except ValueError:
        scores = np.zeros(len(texts), dtype=float)
    idx = np.argsort(scores)[::-1][:top_k]
    return [texts[int(i)] for i in idx]


def _relevant_chunk_texts(
    resume_text: str, relevant_substrings: List[str]
) -> Set[str]:
    chunks = split_resume_into_chunks(resume_text)
    relevant: Set[str] = set()
    for chunk in chunks:
        for sub in relevant_substrings:
            if sub.lower() in chunk["text"].lower():
                relevant.add(chunk["text"])
                break
    return relevant


def evaluate_retrieval(
    top_k: int = 2,
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    include_dense: bool = False,
) -> Dict[str, Any]:
    """
    Evaluates retrieval strategies on benchmark cases that have ground-truth
    relevant chunks using Precision@K, Recall@K, MRR, and latency.
    """
    cases = [
        c
        for c in load_benchmark_cases(benchmark_path)
        if c.get("relevant_chunk_substrings")
    ]

    strategies: Dict[str, Callable[[str, str, int], List[str]]] = {
        "bm25_only": _bm25_only_retrieve,
        "tfidf_cosine_only": _tfidf_only_retrieve,
        "hybrid_bm25_tfidf_rrf": lambda r, q, k: [
            c.text
            for c in retrieve_resume_chunks(
                r,
                q,
                config=RetrieverConfig(top_k=k, use_dense=False, enable_rerank=True),
            ).chunks
        ],
    }

    if include_dense:
        strategies["hybrid_bm25_dense_rrf"] = lambda r, q, k: [
            c.text
            for c in retrieve_resume_chunks(
                r,
                q,
                config=RetrieverConfig(top_k=k, use_dense=True, enable_rerank=True),
            ).chunks
        ]

    results: Dict[str, Any] = {}
    for name, fn in strategies.items():
        precisions, recalls, mrrs, latencies = [], [], [], []
        per_case = []

        for case in cases:
            relevant = _relevant_chunk_texts(
                case["resume_text"], case["relevant_chunk_substrings"]
            )
            t0 = time.perf_counter()
            retrieved = fn(case["resume_text"], case["jd"], top_k)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            p = precision_at_k(retrieved, relevant, top_k)
            r = recall_at_k(retrieved, relevant, top_k)
            m = mean_reciprocal_rank(retrieved, relevant)

            precisions.append(p)
            recalls.append(r)
            mrrs.append(m)
            latencies.append(latency_ms)
            per_case.append(
                {
                    "id": case["id"],
                    f"precision_at_{top_k}": round(p, 4),
                    f"recall_at_{top_k}": round(r, 4),
                    "mrr": round(m, 4),
                    "latency_ms": round(latency_ms, 3),
                }
            )

        results[name] = {
            f"precision_at_{top_k}": round(safe_mean(precisions), 4),
            f"recall_at_{top_k}": round(safe_mean(recalls), 4),
            "mrr": round(safe_mean(mrrs), 4),
            "avg_latency_ms": round(safe_mean(latencies), 3),
            "cases_evaluated": len(cases),
            "per_case": per_case,
        }

    return results
