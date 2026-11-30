from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, model_validator


ConfidenceLevel = Literal["high", "medium", "low", "unverified"]
ValidationStatus = Literal[
    "verified",
    "partially_verified",
    "unverified",
    "insufficient_evidence",
]


def _stringify_evidence(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts = []
        for item in val:
            if isinstance(item, dict):
                q = (
                    item.get("quote")
                    or item.get("supporting_evidence")
                    or item.get("text")
                    or item.get("evidence")
                    or str(item)
                )
                parts.append(str(q))
            else:
                parts.append(str(item))
        return " | ".join(parts)
    if isinstance(val, dict):
        return str(
            val.get("quote")
            or val.get("supporting_evidence")
            or val.get("text")
            or val.get("evidence")
            or val
        )
    return str(val if val is not None else "")


class StrengthItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    point: str = Field(default="", description="Clear strength matching the role")
    strength: str = Field(default="", description="Alternative strength label")
    description: str = Field(default="", description="Alternative description")
    evidence: Union[str, List[Any], Dict[str, Any]] = Field(
        default="",
        description="Exact quote or concrete proof from the retrieved resume chunks",
    )
    supporting_evidence: Union[str, List[Any], Dict[str, Any]] = Field(
        default="",
        description="Traceable supporting text from the retrieved resume chunk",
    )
    chunk_id: str = Field(
        default="",
        description="Source chunk ID (e.g., chunk_001) supporting this strength",
    )
    evidence_confidence: ConfidenceLevel = Field(
        default="unverified",
        description="Deterministic confidence level based on retrieved evidence",
    )
    validation_status: ValidationStatus = Field(
        default="unverified",
        description="Evidence validation status for this strength",
    )
    related_job_requirement: str = Field(
        default="",
        description="Job requirement addressed by this strength",
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_strength_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            p = (
                data.get("point")
                or data.get("strength")
                or data.get("description")
                or ""
            )
            data["point"] = str(p)
            ev = data.get("supporting_evidence") or data.get("evidence") or ""
            ev_str = _stringify_evidence(ev)
            data["supporting_evidence"] = ev_str
            data["evidence"] = ev_str
            if (
                not data.get("chunk_id")
                and isinstance(ev, list)
                and len(ev) > 0
                and isinstance(ev[0], dict)
            ):
                data["chunk_id"] = ev[0].get("chunk_id", "")
        return data

    @model_validator(mode="after")
    def sync_evidence_fields(self) -> "StrengthItem":
        if not self.supporting_evidence and self.evidence:
            self.supporting_evidence = self.evidence
        elif not self.evidence and self.supporting_evidence:
            self.evidence = self.supporting_evidence
        return self


class GapItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    point: str = Field(default="", description="Missing skill or experience gap")
    gap: str = Field(default="", description="Alternative gap label")
    description: str = Field(default="", description="Alternative description")
    job_requirement: str = Field(
        default="",
        description="Specific requirement from the job description",
    )
    related_job_requirement: str = Field(
        default="",
        description="Related job requirement from the job description",
    )
    chunk_id: str = Field(
        default="",
        description="Closest checked chunk ID if partially referenced, else empty",
    )
    supporting_evidence: Union[str, List[Any], Dict[str, Any]] = Field(
        default="No supporting evidence found in retrieved resume chunks.",
        description="Observed context or explicit statement that evidence was not found",
    )
    evidence_confidence: ConfidenceLevel = Field(default="unverified")
    validation_status: Literal[
        "verified",
        "partially_verified",
        "unverified",
        "insufficient_evidence",
        "not_found_in_resume",
    ] = Field(default="not_found_in_resume")

    @model_validator(mode="before")
    @classmethod
    def normalize_gap_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            p = data.get("point") or data.get("gap") or data.get("description") or ""
            data["point"] = str(p)
            req = (
                data.get("related_job_requirement")
                or data.get("job_requirement")
                or ""
            )
            data["related_job_requirement"] = str(req)
            data["job_requirement"] = str(req)
            ev = data.get("supporting_evidence") or ""
            data["supporting_evidence"] = _stringify_evidence(ev)
        return data

    @model_validator(mode="after")
    def sync_requirement_fields(self) -> "GapItem":
        if not self.related_job_requirement and self.job_requirement:
            self.related_job_requirement = self.job_requirement
        elif not self.job_requirement and self.related_job_requirement:
            self.job_requirement = self.related_job_requirement
        return self


class RecommendationItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    recommendation: str = Field(
        default="",
        description="Actionable resume improvement grounded in retrieved resume evidence",
    )
    description: str = Field(default="", description="Alternative description")
    supporting_evidence: Union[str, List[Any], Dict[str, Any]] = Field(
        default="",
        description="Exact or closely matched evidence from the retrieved resume chunk",
    )
    chunk_id: str = Field(
        default="",
        description="Source chunk ID backing this recommendation",
    )
    evidence_confidence: ConfidenceLevel = Field(default="unverified")
    validation_status: ValidationStatus = Field(default="unverified")
    related_job_requirement: str = Field(
        default="",
        description="Job requirement this recommendation addresses",
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_rec_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            rec = (
                data.get("recommendation")
                or data.get("description")
                or ""
            )
            data["recommendation"] = str(rec)
            ev = data.get("supporting_evidence") or ""
            data["supporting_evidence"] = _stringify_evidence(ev)
        return data


class WebSource(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source_title: str = Field(default="")
    source_url: str = Field(default="")
    evidence_snippet: str = Field(default="")
    verification_status: Literal["retrieved", "unavailable", "unverified"] = Field(
        default="retrieved"
    )


class WebVerificationResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    company_name: str = Field(default="")
    verification_status: Literal[
        "sources_found",
        "could_not_verify",
        "skipped",
        "error",
    ] = Field(default="skipped")
    summary: str = Field(default="")
    sources: List[WebSource] = Field(default_factory=list)
    disclaimer: str = Field(
        default=(
            "Search snippets are informational references only and do not "
            "independently verify employer legitimacy."
        )
    )


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(extra="ignore")

    chunk_id: str
    section: str = "General"
    text: str
    bm25_score: float = 0.0
    dense_score: float = 0.0
    tfidf_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None
    retrieval_method: str = "bm25+tfidf+rrf"


class EvidenceValidationResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    is_sufficient: bool = False
    has_relevant_chunks: bool = False
    retrieved_chunk_count: int = 0
    supported_recommendations_count: int = 0
    total_recommendations_count: int = 0
    evidence_coverage: float = 0.0
    unsupported_claims: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    insufficient_evidence_warning: str = ""
    requires_critic_review: bool = False
    validation_status: Literal[
        "passed",
        "needs_critic_review",
        "insufficient_evidence",
    ] = "insufficient_evidence"


class ReasoningOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    match_score: int = Field(
        default=0,
        ge=0,
        le=100,
        description="ATS & role fit score from 0 to 100",
    )
    match_summary: str = Field(
        default="",
        description="2-3 sentence executive summary of candidate fit",
    )
    strengths: List[StrengthItem] = Field(default_factory=list)
    gaps: List[GapItem] = Field(default_factory=list)
    why_this_matches: List[str] = Field(default_factory=list)
    recommendations: List[RecommendationItem] = Field(default_factory=list)
    resume_improvements: List[str] = Field(default_factory=list)
    things_to_consider: List[str] = Field(default_factory=list)
    evidence_status: Literal[
        "verified",
        "partially_verified",
        "insufficient_evidence",
        "unverified",
    ] = Field(default="unverified")
    insufficient_evidence_warning: str = Field(default="")
    validation_warnings: List[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def validate_score_range(cls, data: Any) -> Any:
        if isinstance(data, dict) and "match_score" in data:
            try:
                score = int(data["match_score"])
                if score < 0 or score > 100:
                    raise ValueError(
                        f"match_score {score} is outside allowed range 0..100."
                    )
            except (TypeError, ValueError) as exc:
                if "outside allowed range" in str(exc):
                    raise
                raise ValueError("match_score must be an integer between 0 and 100.") from exc
        return data

    @model_validator(mode="after")
    def sync_recommendations_and_improvements(self) -> "ReasoningOutput":
        if self.recommendations and not self.resume_improvements:
            self.resume_improvements = [
                item.recommendation
                for item in self.recommendations
                if item.recommendation.strip()
            ]
        elif self.resume_improvements and not self.recommendations:
            self.recommendations = [
                RecommendationItem(recommendation=text)
                for text in self.resume_improvements
                if str(text).strip()
            ]
        return self


def normalize_reasoning_dict(reasoning: Dict[str, Any]) -> Dict[str, Any]:
    """Validates and normalizes a reasoning dict while preserving extra metadata keys."""
    extra_keys = {k: v for k, v in reasoning.items() if str(k).startswith("_")}
    validated = ReasoningOutput.model_validate(reasoning)
    normalized = validated.model_dump()
    normalized.update(extra_keys)
    return normalized
