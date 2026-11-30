import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from analysis.analyzer import SAFETY_TERMS
from matching.schemas import (
    EvidenceValidationResult,
    ReasoningOutput,
    RecommendationItem,
    RetrievedChunk,
    StrengthItem,
)

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "will",
    "with",
    "you",
    "your",
    "using",
    "used",
    "use",
    "experience",
    "skills",
    "role",
    "candidate",
    "work",
    "working",
}

NUMERIC_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?(?:[%+kKmMbBxX])?\b")
YEAR_RANGE_RE = re.compile(r"^(?:19|20)\d{2}$")


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-zA-Z0-9+#._-]+", (text or "").lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def _stem_token(token: str) -> str:
    if len(token) > 5:
        for suffix in ("ing", "ed", "es", "s"):
            if token.endswith(suffix) and len(token) - len(suffix) >= 4:
                return token[: -len(suffix)]
    return token


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _extract_numeric_claims(text: str) -> List[str]:
    claims = []
    for match in NUMERIC_TOKEN_RE.findall(text or ""):
        if YEAR_RANGE_RE.match(match):
            continue
        claims.append(match.lower())
    return claims


def _contains_safety_leak(text: str) -> bool:
    lowered = (text or "").lower()
    return any(term in lowered for term in SAFETY_TERMS)


def _match_chunk_for_evidence(
    evidence_text: str,
    claim_text: str,
    chunk_records: Sequence[RetrievedChunk],
    cited_chunk_id: str = "",
) -> Tuple[Optional[RetrievedChunk], float, str]:
    """
    Matches evidence/claim text against retrieved chunks.

    Returns (matched_chunk, overlap_score, match_kind).
    """
    if not chunk_records:
        return None, 0.0, "none"

    chunk_by_id = {c.chunk_id: c for c in chunk_records}
    candidates: List[RetrievedChunk] = []
    if cited_chunk_id and cited_chunk_id in chunk_by_id:
        candidates = [chunk_by_id[cited_chunk_id]]
    else:
        candidates = list(chunk_records)

    norm_evidence = _normalize_whitespace(evidence_text)
    evidence_tokens = set(_tokenize(evidence_text))
    claim_tokens = set(_tokenize(claim_text))

    best_chunk: Optional[RetrievedChunk] = None
    best_score = 0.0
    best_kind = "none"

    for chunk in candidates:
        norm_chunk = _normalize_whitespace(chunk.text)
        chunk_tokens = set(_tokenize(chunk.text))
        if not chunk_tokens:
            continue

        if norm_evidence and len(norm_evidence) >= 12 and norm_evidence in norm_chunk:
            return chunk, 1.0, "exact"

        if evidence_tokens:
            overlap = len(evidence_tokens & chunk_tokens) / max(len(evidence_tokens), 1)
            if overlap > best_score:
                best_score = overlap
                best_chunk = chunk
                best_kind = "evidence_overlap"

        if claim_tokens and not evidence_tokens:
            overlap = len(claim_tokens & chunk_tokens) / max(len(claim_tokens), 1)
            if overlap > best_score:
                best_score = overlap
                best_chunk = chunk
                best_kind = "claim_overlap"

    return best_chunk, best_score, best_kind


def _coerce_chunk_records(
    retrieved_chunks: Sequence[str],
    chunk_records: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[RetrievedChunk]:
    if chunk_records:
        coerced: List[RetrievedChunk] = []
        for idx, rec in enumerate(chunk_records, 1):
            if isinstance(rec, RetrievedChunk):
                coerced.append(rec)
            elif isinstance(rec, dict):
                data = dict(rec)
                data.setdefault("chunk_id", f"chunk_{idx:03d}")
                coerced.append(RetrievedChunk.model_validate(data))
        return coerced

    return [
        RetrievedChunk(
            chunk_id=f"chunk_{idx:03d}",
            section="General",
            text=text,
            retrieval_method="legacy",
        )
        for idx, text in enumerate(retrieved_chunks, 1)
        if str(text).strip()
    ]


def validate_evidence(
    reasoning: Dict[str, Any],
    retrieved_chunks: Sequence[str],
    job_text: str,
    chunk_records: Optional[Sequence[Dict[str, Any]]] = None,
    min_chunk_chars: int = 35,
    min_chunk_tokens: int = 6,
) -> Tuple[Dict[str, Any], EvidenceValidationResult]:
    """
    Deterministically validates retrieved context sufficiency and grounds
    strengths/recommendations against the retrieved resume chunks.
    """
    records = _coerce_chunk_records(retrieved_chunks, chunk_records)
    model_obj = ReasoningOutput.model_validate(reasoning)
    extra_keys = {k: v for k, v in reasoning.items() if str(k).startswith("_")}

    combined_chunk_text = "\n".join(c.text for c in records)
    combined_tokens = _tokenize(combined_chunk_text)
    jd_tokens = set(_tokenize(job_text))
    chunk_token_set = set(combined_tokens)

    jd_overlap_count = len(jd_tokens & chunk_token_set)
    if jd_overlap_count == 0 and jd_tokens and chunk_token_set:
        jd_stems = {_stem_token(t) for t in jd_tokens}
        chunk_stems = {_stem_token(t) for t in chunk_token_set}
        jd_overlap_count = len(jd_stems & chunk_stems)
    max_semantic_score = max(
        [max(c.dense_score, c.tfidf_score) for c in records],
        default=0.0,
    )

    warnings: List[str] = []
    unsupported_claims: List[str] = []

    has_chunks = len(records) > 0 and len(combined_chunk_text.strip()) >= min_chunk_chars
    has_enough_tokens = len(combined_tokens) >= min_chunk_tokens
    has_relevant_chunks = bool(
        has_chunks
        and has_enough_tokens
        and (
            jd_overlap_count >= 1
            or max_semantic_score >= 0.20
            or not jd_tokens
        )
    )

    if not records:
        warnings.append("No resume chunks were retrieved for this job description.")
    elif not has_enough_tokens or not has_chunks:
        warnings.append(
            "Retrieved resume content is too sparse to support reliable matching."
        )
    elif not has_relevant_chunks:
        warnings.append(
            "Retrieved resume chunks show insufficient relevance to the target job description."
        )

    is_sufficient = bool(has_chunks and has_enough_tokens and has_relevant_chunks)

    valid_chunk_ids = {c.chunk_id for c in records}
    chunk_numbers = set(_extract_numeric_claims(combined_chunk_text))
    jd_numbers = set(_extract_numeric_claims(job_text))

    # Validate strengths
    validated_strengths: List[StrengthItem] = []
    for item in model_obj.strengths:
        if _contains_safety_leak(f"{item.point} {item.supporting_evidence}"):
            unsupported_claims.append(
                f"Safety term leaked into strength: {item.point}"
            )
            continue

        if item.chunk_id and item.chunk_id not in valid_chunk_ids:
            unsupported_claims.append(
                f"Strength '{item.point}' cited unknown chunk_id '{item.chunk_id}'."
            )
            item.validation_status = "unverified"
            item.evidence_confidence = "low"
            item.chunk_id = ""

        matched_chunk, overlap, match_kind = _match_chunk_for_evidence(
            item.supporting_evidence or item.evidence,
            item.point,
            records,
            item.chunk_id,
        )

        claim_nums = _extract_numeric_claims(
            f"{item.point} {item.supporting_evidence}"
        )
        missing_nums = [n for n in claim_nums if n not in chunk_numbers]
        if missing_nums:
            unsupported_claims.append(
                f"Strength '{item.point}' contains numbers not found in retrieved resume chunks: {', '.join(missing_nums)}."
            )

        if not is_sufficient or matched_chunk is None or overlap < 0.35:
            item.validation_status = (
                "insufficient_evidence" if not is_sufficient else "unverified"
            )
            item.evidence_confidence = "low" if is_sufficient else "unverified"
            if is_sufficient:
                unsupported_claims.append(
                    f"Strength '{item.point}' lacks sufficient supporting evidence in retrieved chunks."
                )
        elif missing_nums:
            item.chunk_id = matched_chunk.chunk_id
            item.validation_status = "partially_verified"
            item.evidence_confidence = "low"
        elif match_kind == "exact" or overlap >= 0.65:
            item.chunk_id = matched_chunk.chunk_id
            item.validation_status = "verified"
            item.evidence_confidence = "high"
        else:
            item.chunk_id = matched_chunk.chunk_id
            item.validation_status = "partially_verified"
            item.evidence_confidence = "medium"

        validated_strengths.append(item)

    # Validate recommendations
    validated_recs: List[RecommendationItem] = []
    supported_recs = 0
    for rec in model_obj.recommendations:
        if _contains_safety_leak(
            f"{rec.recommendation} {rec.supporting_evidence} {rec.related_job_requirement}"
        ):
            unsupported_claims.append(
                f"Safety term leaked into recommendation: {rec.recommendation}"
            )
            continue

        if rec.chunk_id and rec.chunk_id not in valid_chunk_ids:
            unsupported_claims.append(
                f"Recommendation '{rec.recommendation[:60]}' cited unknown chunk_id '{rec.chunk_id}'."
            )
            rec.chunk_id = ""

        matched_chunk, overlap, match_kind = _match_chunk_for_evidence(
            rec.supporting_evidence,
            rec.recommendation,
            records,
            rec.chunk_id,
        )

        # Check numeric claims in recommendation/evidence against retrieved chunks (and allow JD numbers in recommendation text if not claimed as resume evidence)
        ev_nums = _extract_numeric_claims(rec.supporting_evidence)
        rec_nums = _extract_numeric_claims(rec.recommendation)
        ungrounded_ev_nums = [n for n in ev_nums if n not in chunk_numbers]
        ungrounded_rec_nums = [
            n for n in rec_nums if n not in chunk_numbers and n not in jd_numbers
        ]
        missing_nums = sorted(set(ungrounded_ev_nums + ungrounded_rec_nums))

        if missing_nums:
            unsupported_claims.append(
                f"Recommendation contains unsupported numeric claims ({', '.join(missing_nums)}): {rec.recommendation[:80]}"
            )

        if not is_sufficient:
            rec.validation_status = "insufficient_evidence"
            rec.evidence_confidence = "unverified"
        elif matched_chunk is not None and overlap >= 0.55 and not missing_nums:
            rec.chunk_id = matched_chunk.chunk_id
            if not rec.supporting_evidence:
                rec.supporting_evidence = matched_chunk.text[:220]
            rec.validation_status = "verified"
            rec.evidence_confidence = "high" if match_kind == "exact" or overlap >= 0.75 else "medium"
            supported_recs += 1
        elif matched_chunk is not None and overlap >= 0.30 and not missing_nums:
            rec.chunk_id = matched_chunk.chunk_id
            if not rec.supporting_evidence:
                rec.supporting_evidence = matched_chunk.text[:220]
            rec.validation_status = "partially_verified"
            rec.evidence_confidence = "medium"
            supported_recs += 1
        else:
            rec.validation_status = "unverified"
            rec.evidence_confidence = "low"
            unsupported_claims.append(
                f"Recommendation lacks verifiable resume chunk evidence: {rec.recommendation[:80]}"
            )

        validated_recs.append(rec)

    # Filter safety terms out of why_this_matches / things_to_consider and flag unsupported numbers
    cleaned_why: List[str] = []
    for item in model_obj.why_this_matches:
        if _contains_safety_leak(item):
            unsupported_claims.append(f"Safety term leaked into why_this_matches: {item}")
            continue
        why_nums = [
            n
            for n in _extract_numeric_claims(item)
            if n not in chunk_numbers and n not in jd_numbers
        ]
        if why_nums:
            unsupported_claims.append(
                f"why_this_matches contains unsupported numeric claims ({', '.join(why_nums)}): {item[:80]}"
            )
        cleaned_why.append(item)
    model_obj.why_this_matches = cleaned_why

    if _contains_safety_leak(model_obj.match_summary):
        unsupported_claims.append(
            "Safety term leaked into match_summary."
        )
        model_obj.match_summary = (
            "Candidate evaluation based strictly on legitimate job qualifications."
        )

    summary_nums = [
        n
        for n in _extract_numeric_claims(model_obj.match_summary)
        if n not in chunk_numbers and n not in jd_numbers
    ]
    if summary_nums:
        unsupported_claims.append(
            f"match_summary contains unsupported numeric claims ({', '.join(summary_nums)})."
        )

    model_obj.things_to_consider = [
        item for item in model_obj.things_to_consider if not _contains_safety_leak(item)
    ]
    model_obj.gaps = [
        gap
        for gap in model_obj.gaps
        if not _contains_safety_leak(f"{gap.point} {gap.job_requirement}")
    ]

    insufficient_warning = ""
    if not is_sufficient:
        insufficient_warning = (
            "Insufficient retrieved resume evidence to reliably support tailored "
            "recommendations or verify candidate fit for this job description. "
            + " ".join(warnings)
        ).strip()
        model_obj.evidence_status = "insufficient_evidence"
        model_obj.insufficient_evidence_warning = insufficient_warning
        model_obj.validation_warnings = list(warnings)
        # Do not expose speculative recommendations when evidence is insufficient
        if not validated_recs:
            model_obj.resume_improvements = []
        else:
            model_obj.recommendations = validated_recs
            model_obj.resume_improvements = [
                r.recommendation for r in validated_recs
            ]
    else:
        model_obj.recommendations = validated_recs
        model_obj.resume_improvements = [r.recommendation for r in validated_recs]
        has_any_verified = any(
            r.validation_status == "verified" for r in validated_recs
        ) or any(s.validation_status == "verified" for s in validated_strengths)
        if unsupported_claims:
            model_obj.evidence_status = (
                "partially_verified" if has_any_verified else "unverified"
            )
            warnings.extend(unsupported_claims)
        elif validated_recs or validated_strengths:
            if any(
                r.validation_status in {"unverified", "partially_verified"}
                for r in validated_recs
            ) or any(
                s.validation_status in {"unverified", "partially_verified"}
                for s in validated_strengths
            ):
                model_obj.evidence_status = "partially_verified"
            else:
                model_obj.evidence_status = "verified"
        else:
            model_obj.evidence_status = "unverified"
        model_obj.insufficient_evidence_warning = ""
        model_obj.validation_warnings = list(warnings)

    model_obj.strengths = validated_strengths

    total_recs = len(validated_recs)
    coverage = (supported_recs / total_recs) if total_recs > 0 else (1.0 if is_sufficient else 0.0)

    needs_review = bool(
        is_sufficient
        and (
            bool(unsupported_claims)
            or any(
                r.validation_status in {"unverified", "partially_verified"}
                for r in validated_recs
            )
            or any(
                s.validation_status in {"unverified", "partially_verified"}
                for s in validated_strengths
            )
        )
    )

    if not is_sufficient:
        validation_status = "insufficient_evidence"
    elif needs_review:
        validation_status = "needs_critic_review"
    else:
        validation_status = "passed"

    validation_result = EvidenceValidationResult(
        is_sufficient=is_sufficient,
        has_relevant_chunks=has_relevant_chunks,
        retrieved_chunk_count=len(records),
        supported_recommendations_count=supported_recs,
        total_recommendations_count=total_recs,
        evidence_coverage=round(coverage, 4),
        unsupported_claims=unsupported_claims,
        warnings=warnings,
        insufficient_evidence_warning=insufficient_warning,
        requires_critic_review=needs_review,
        validation_status=validation_status,
    )

    out_dict = model_obj.model_dump()
    out_dict.update(extra_keys)
    return out_dict, validation_result
